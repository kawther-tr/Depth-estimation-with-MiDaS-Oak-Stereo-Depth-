import cv2
import depthai as dai
import numpy as np
import torch
from ultralytics import YOLO
from scipy.interpolate import RectBivariateSpline
from collections import deque

# ============================================================
#  YOLO OAK-D Lite (BLOB)
# ============================================================
BLOB_PATH = "best.blob"   # ton modèle YOLO compilé pour le VPU

# ============================================================
#  Charger MiDaS Small
# ============================================================
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=True)
midas.to("cpu")
midas.eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform

# ============================================================
#  Filtrage profondeur
# ============================================================
alpha = 0.2
previous_depth = 0.0
depth_history = deque(maxlen=3)
RGB_FPS = 30
DEPTH_FPS = 30
scale_factor = 9.4
offset = 0.2

def apply_ema_filter(current_depth):
    global previous_depth
    filtered_depth = alpha * current_depth + (1 - alpha) * previous_depth
    previous_depth = filtered_depth
    return filtered_depth

def depth_to_distance(depth_value):
    return depth_value * scale_factor + offset

# ============================================================
#  Pipeline DepthAI
# ============================================================
def create_pipeline():
    pipeline = dai.Pipeline()

    # ========== Camera RGB ==========
    cam = pipeline.createColorCamera()
    cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    cam.setPreviewSize(640, 640)
    cam.setInterleaved(False)
    cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    cam.setFps(RGB_FPS)

    xout_rgb = pipeline.createXLinkOut()
    xout_rgb.setStreamName("rgb")
    cam.preview.link(xout_rgb.input)

    # ========== Mono Cameras ==========
    monoL = pipeline.createMonoCamera()
    monoR = pipeline.createMonoCamera()
    monoL.setBoardSocket(dai.CameraBoardSocket.CAM_B)
    monoR.setBoardSocket(dai.CameraBoardSocket.CAM_C)
    monoL.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    monoR.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    monoL.setFps(DEPTH_FPS)
    monoR.setFps(DEPTH_FPS)

    # ========== Stereo Depth ==========
    stereo = pipeline.createStereoDepth()
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_ACCURACY)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    stereo.setOutputSize(640, 640)
    stereo.setSubpixel(True)
    stereo.setLeftRightCheck(True)

    config = stereo.initialConfig.get()

    # Speckle filter - rejette pixels aberrants
    config.postProcessing.speckleFilter.enable = True
    config.postProcessing.speckleFilter.speckleRange = 60

    # Temporal filter - lisse entre frames (aide pour objets en mouvement lent)
    config.postProcessing.temporalFilter.enable = True

    # Spatial filter - lisse spatialement
    config.postProcessing.spatialFilter.enable = True
    config.postProcessing.spatialFilter.holeFillingRadius = 3
    config.postProcessing.spatialFilter.numIterations = 1

    # Range valide
    config.postProcessing.thresholdFilter.minRange = 200    # 20cm
    config.postProcessing.thresholdFilter.maxRange = 8000   # 8m

    stereo.initialConfig.set(config)

    monoL.out.link(stereo.left)
    monoR.out.link(stereo.right)

    xout_depth = pipeline.createXLinkOut()
    xout_depth.setStreamName("depth")
    stereo.depth.link(xout_depth.input)

    # ========== YOLO ==========
    nn = pipeline.createYoloDetectionNetwork()
    nn.setBlobPath(BLOB_PATH)
    nn.setConfidenceThreshold(0.5)
    nn.setIouThreshold(0.5)
    nn.setNumClasses(1)
    nn.setCoordinateSize(4)
    nn.setAnchors([])
    nn.setAnchorMasks({})
    cam.preview.link(nn.input)

    xout_nn = pipeline.createXLinkOut()
    xout_nn.setStreamName("nn")
    nn.out.link(xout_nn.input)

    return pipeline


# ============================================================
#  RUN PIPELINE
# ============================================================
pipeline = create_pipeline()
device = dai.Device(pipeline)

q_rgb = device.getOutputQueue("rgb", maxSize=1, blocking=False)
q_nn = device.getOutputQueue("nn", maxSize=1, blocking=False)

print("Pipeline running...")

# ============================================================
#  MAIN LOOP
# ============================================================
while True:
    in_rgb = q_rgb.get()
    frame = in_rgb.getCvFrame()

    in_nn = q_nn.get()
    detections = in_nn.detections

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # ========================================
    # YOLO BLOB detections
    # ========================================
    if len(detections) > 0:
        det = max(detections, key=lambda d: d.confidence)

        # convert normalized YOLO coords → pixel coords
        x1 = int(det.xmin * frame.shape[1])
        y1 = int(det.ymin * frame.shape[0])
        x2 = int(det.xmax * frame.shape[1])
        y2 = int(det.ymax * frame.shape[0])

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)

        # ========================================
        # MiDaS depth (CPU)
        # ========================================
        imgbatch = transform(img_rgb).to("cpu")
        with torch.no_grad():
            prediction = midas(imgbatch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()

        depth_map = prediction.cpu().numpy()
        depth_norm = cv2.normalize(depth_map, None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)

        # interpolation
        h, w = depth_norm.shape
        spline = RectBivariateSpline(np.arange(h), np.arange(w), depth_norm)

        # patch 5×5 autour du centre
        ps = 2
        x_min, x_max = max(cx-ps,0), min(cx+ps, w-1)
        y_min, y_max = max(cy-ps,0), min(cy+ps, h-1)
        patch = depth_norm[y_min:y_max+1, x_min:x_max+1]
        depth_point = np.mean(patch)

        # filtrage
        depth_history.append(depth_point)
        depth_avg = np.mean(depth_history)
        depth_filtered = apply_ema_filter(depth_avg)

        distance_m = depth_to_distance(depth_filtered)

        cv2.putText(frame, f"Depth: {distance_m:.2f} m",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255,255,255), 2)

    cv2.imshow("OAK-D Lite RGB + MiDaS Depth", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cv2.destroyAllWindows()