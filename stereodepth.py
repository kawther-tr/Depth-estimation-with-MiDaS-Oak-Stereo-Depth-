import cv2
import depthai as dai
import numpy as np
from collections import deque

# -----------------------------
# Paramètres
# -----------------------------
alpha = 0.3          # EMA (plus élevé = plus réactif au mouvement)
RGB_FPS = 30
DEPTH_FPS = 30
BLOB_PATH = "best.blob"

previous_depth = 0.0

def apply_ema_filter(current_depth):
    global previous_depth
    filtered = alpha * current_depth + (1 - alpha) * previous_depth
    previous_depth = filtered
    return filtered

# -----------------------------
# Pipeline OAK-D Lite
# -----------------------------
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

# -----------------------------
# Mesure de profondeur robuste
# Prend la médiane d'une zone 5x5 autour du centre
# (plus fiable qu'un seul pixel, surtout pour un objet en mouvement)
# -----------------------------
def get_median_depth(depth_frame, cx, cy, patch=5):
    h, w = depth_frame.shape
    x1 = max(0, cx - patch)
    x2 = min(w, cx + patch)
    y1 = max(0, cy - patch)
    y2 = min(h, cy + patch)
    patch_vals = depth_frame[y1:y2, x1:x2].flatten()
    # Exclure les zéros (pixels invalides)
    valid = patch_vals[patch_vals > 0]
    if len(valid) == 0:
        return 0.0
    return float(np.median(valid)) / 1000.0   # mm → mètres

# -----------------------------
# Run
# -----------------------------
pipeline = create_pipeline()

with dai.Device(pipeline) as device:
    rgb_q   = device.getOutputQueue("rgb",   maxSize=1, blocking=False)
    depth_q = device.getOutputQueue("depth", maxSize=1, blocking=False)
    nn_q    = device.getOutputQueue("nn",    maxSize=1, blocking=False)

    cv2.namedWindow("OAK-D Stereo + YOLO", cv2.WINDOW_NORMAL)

    while True:
        in_rgb   = rgb_q.get()
        in_depth = depth_q.get()
        in_nn    = nn_q.get()

        frame     = in_rgb.getCvFrame()
        depth_map = in_depth.getFrame()   # uint16, mm

        h, w = frame.shape[:2]

        for det in in_nn.detections:
            x1 = int(det.xmin * w)
            y1 = int(det.ymin * h)
            x2 = int(det.xmax * w)
            y2 = int(det.ymax * h)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Profondeur médiane sur patch 5x5 (robuste aux pixels invalides)
            depth_m = get_median_depth(depth_map, cx, cy, patch=5)

            # EMA uniquement si valeur valide
            if depth_m > 0:
                depth_filtered = apply_ema_filter(depth_m)
            else:
                depth_filtered = previous_depth

            # Affichage
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

            label = f"{depth_filtered:.2f} m" if depth_filtered > 0 else "N/A"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("OAK-D Stereo + YOLO", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()