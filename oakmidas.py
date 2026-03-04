import depthai as dai
import cv2
import torch
import numpy as np
import supervision as sv
from collections import deque

# ============================================================
# PARAMS
# ============================================================
BLOB_PATH    = "best.blob"
RGB_FPS      = 30
DEPTH_FPS    = 30
ALPHA_EMA    = 0.35       # EMA réactivité (plus haut = plus réactif)
previous_depth = 0.0

# Calibration MiDaS → mètres
# MiDaS donne une profondeur INVERSE relative : grande valeur = objet proche
#
MIDAS_A = 2.14
MIDAS_B = 0.1357

# Poids fusion stereo / MiDaS (0=MiDaS only, 1=stereo only)
# Le stereo est prioritaire quand valide
STEREO_WEIGHT = 0.7
MIDAS_WEIGHT  = 0.3

# Mode calibration : affiche les valeurs brutes pour ajuster MIDAS_A et MIDAS_B
CALIBRATE_MODE = False

# ============================================================
# EMA
# ============================================================
def apply_ema(current):
    global previous_depth
    filtered = ALPHA_EMA * current + (1 - ALPHA_EMA) * previous_depth
    previous_depth = filtered
    return filtered

# ============================================================
# MiDaS
# ============================================================
print("Chargement MiDaS...")
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=True)
midas.to("cpu").eval()
transform = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform
print("MiDaS prêt.")

def run_midas(frame_bgr):
    """Retourne la depth map MiDaS normalisée (valeurs inversées : grand = proche)"""
    img_rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    batch    = transform(img_rgb).to("cpu")
    with torch.no_grad():
        pred = midas(batch)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=frame_bgr.shape[:2],
            mode='bicubic',
            align_corners=False
        ).squeeze()
    depth_np = pred.cpu().numpy()
    # Normaliser 0→1 (1 = le plus proche)
    depth_norm = cv2.normalize(depth_np, None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)
    return depth_norm

def midas_to_meters(midas_val):
    """
    Convertit valeur MiDaS normalisée → mètres
    Formule inverse : depth_m = A / (val + B)
    midas_val proche de 1 → objet très proche
    midas_val proche de 0 → objet loin
    """
    return MIDAS_A / (midas_val + MIDAS_B)

def get_midas_depth_roi(depth_norm, x1, y1, x2, y2):
    """Médiane MiDaS sur la ROI bbox (robuste aux outliers)"""
    roi = depth_norm[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    return float(np.median(roi))

# ============================================================
# SpatialLocationCalculator helper
# ============================================================
def send_slc_roi(cfg_queue, xmin_n, ymin_n, xmax_n, ymax_n):
    """Envoie une ROI normalisée au SpatialLocationCalculator"""
    cfg      = dai.SpatialLocationCalculatorConfig()
    roi_data = dai.SpatialLocationCalculatorConfigData()
    roi_data.depthThresholds.lowerThreshold = 100
    roi_data.depthThresholds.upperThreshold = 8000
    roi_data.calculationAlgorithm = dai.SpatialLocationCalculatorAlgorithm.MEAN
    margin = 0.02
    shrink = 0.08  # réduire la ROI de 8% pour éviter le fond
    bw = xmax_n - xmin_n
    bh = ymax_n - ymin_n
    roi_data.roi = dai.Rect(
        dai.Point2f(max(margin, xmin_n + shrink * bw),
                    max(margin, ymin_n + shrink * bh)),
        dai.Point2f(min(1-margin, xmax_n - shrink * bw),
                    min(1-margin, ymax_n - shrink * bh))
    )
    cfg.addROI(roi_data)
    cfg_queue.send(cfg)

# ============================================================
# HSV Ball Tracker (fallback quand YOLO ne détecte pas)
# ============================================================
class HSVBallTracker:
    """
    Détecte un ballon par couleur HSV.
    Utilisé comme fallback quand YOLO échoue (flou, occultation, lumière).
    Ajuste les plages HSV selon la couleur de ton ballon.
    """
    def __init__(self):
        # ---- Ajuste ces valeurs selon la couleur de ton ballon ----
        # Exemple : ballon orange
        self.lower = np.array([5,  120, 120])
        self.upper = np.array([25, 255, 255])
        # Pour ballon blanc : lower=[0,0,200], upper=[180,30,255]
        # Pour ballon jaune : lower=[20,100,100], upper=[35,255,255]
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(self, frame_bgr):
        """
        Retourne (x1,y1,x2,y2,cx,cy,conf) ou None
        conf est basée sur la taille du contour détecté
        """
        hsv  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower, self.upper)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < 80:   # trop petit → faux positif
            return None

        ((cx, cy), radius) = cv2.minEnclosingCircle(c)
        cx, cy, r = int(cx), int(cy), int(radius)
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = cx + r, cy + r
        conf = min(1.0, area / 3000.0)  # pseudo-confiance
        return (x1, y1, x2, y2, cx, cy, conf)

# ============================================================
# Pipeline DepthAI
# ============================================================
def create_pipeline():
    pipeline = dai.Pipeline()

    # ----- RGB -----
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

    # ----- Mono -----
    monoL = pipeline.createMonoCamera()
    monoR = pipeline.createMonoCamera()
    monoL.setBoardSocket(dai.CameraBoardSocket.CAM_B)
    monoR.setBoardSocket(dai.CameraBoardSocket.CAM_C)
    monoL.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    monoR.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
    monoL.setFps(DEPTH_FPS)
    monoR.setFps(DEPTH_FPS)

    # ----- Stereo -----
    stereo = pipeline.createStereoDepth()
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_ACCURACY)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    stereo.setOutputSize(640, 640)
    stereo.setSubpixel(True)
    stereo.setLeftRightCheck(True)

    cfg = stereo.initialConfig.get()
    cfg.postProcessing.speckleFilter.enable  = True
    cfg.postProcessing.speckleFilter.speckleRange = 60
    cfg.postProcessing.temporalFilter.enable = True
    cfg.postProcessing.spatialFilter.enable  = True
    cfg.postProcessing.spatialFilter.holeFillingRadius = 3
    cfg.postProcessing.spatialFilter.numIterations     = 2
    cfg.postProcessing.thresholdFilter.minRange = 100
    cfg.postProcessing.thresholdFilter.maxRange = 8000
    stereo.initialConfig.set(cfg)

    monoL.out.link(stereo.left)
    monoR.out.link(stereo.right)

    xout_depth = pipeline.createXLinkOut()
    xout_depth.setStreamName("depth")
    stereo.depth.link(xout_depth.input)

    # ----- SpatialLocationCalculator -----
    slc = pipeline.createSpatialLocationCalculator()
    slc.inputConfig.setWaitForMessage(False)  # ✅ non-bloquant
    stereo.depth.link(slc.inputDepth)

    xout_slc = pipeline.createXLinkOut()
    xout_slc.setStreamName("slc")
    slc.out.link(xout_slc.input)

    xin_slc = pipeline.createXLinkIn()
    xin_slc.setStreamName("slc_cfg")
    xin_slc.out.link(slc.inputConfig)

    # ----- YOLO -----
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
# MAIN
# ============================================================
pipeline    = create_pipeline()
hsv_tracker = HSVBallTracker()

with dai.Device(pipeline) as device:
    q_rgb     = device.getOutputQueue("rgb",     maxSize=1, blocking=False)
    q_depth   = device.getOutputQueue("depth",   maxSize=1, blocking=False)
    q_nn      = device.getOutputQueue("nn",      maxSize=1, blocking=False)
    q_slc     = device.getOutputQueue("slc",     maxSize=1, blocking=False)
    q_slc_cfg = device.getInputQueue("slc_cfg")

    # ✅ Envoyer une ROI par défaut au démarrage (centre de l'image)
    # Évite que SLC se bloque en attendant la première config
    send_slc_roi(q_slc_cfg, 0.4, 0.4, 0.6, 0.6)

    byte_tracker  = sv.ByteTrack()
    midas_depth_cache = None   # dernière depth map MiDaS calculée
    last_valid_depth  = 0.0
    frame_count       = 0

    cv2.namedWindow("OAK-D | YOLO+HSV+MiDaS+Stereo", cv2.WINDOW_NORMAL)

    while True:
        in_rgb   = q_rgb.get()
        in_depth = q_depth.get()
        in_nn    = q_nn.get()

        frame_rgb   = in_rgb.getCvFrame()
        depth_frame = in_depth.getFrame()
        frame_h, frame_w = frame_rgb.shape[:2]
        frame_count += 1

        # =========================================================
        # DÉTECTION : YOLO + ByteTrack
        # =========================================================
        nn_dets = in_nn.detections
        source  = None   # "yolo" ou "hsv"

        if len(nn_dets) > 0:
            xyxy_list, confs, ids = [], [], []
            for d in nn_dets:
                xyxy_list.append([int(d.xmin*frame_w), int(d.ymin*frame_h),
                                   int(d.xmax*frame_w), int(d.ymax*frame_h)])
                confs.append(d.confidence)
                ids.append(d.label)

            sv_dets = sv.Detections(
                xyxy=np.array(xyxy_list, dtype=np.float32),
                confidence=np.array(confs),
                class_id=np.array(ids)
            )
            sv_dets = byte_tracker.update_with_detections(sv_dets)
            source  = "yolo"

        else:
            # =========================================================
            # FALLBACK : HSV tracker quand YOLO échoue
            # (flou de mouvement, changement de luminosité)
            # =========================================================
            hsv_result = hsv_tracker.detect(frame_rgb)
            if hsv_result is not None:
                hx1, hy1, hx2, hy2, hcx, hcy, hconf = hsv_result
                sv_dets = sv.Detections(
                    xyxy=np.array([[hx1, hy1, hx2, hy2]], dtype=np.float32),
                    confidence=np.array([hconf]),
                    class_id=np.array([0])
                )
                source = "hsv"
            else:
                sv_dets = sv.Detections.empty()

        # =========================================================
        # DEPTH FUSION : MiDaS + SpatialLocationCalculator
        # =========================================================
        # MiDaS calculé 1x/frame seulement si détection présente
        # (évite calcul inutile si pas de ball)
        if len(sv_dets) > 0:
            # MiDaS : recalculer seulement toutes les 2 frames (optimisation CPU)
            if frame_count % 2 == 0 or midas_depth_cache is None:
                midas_depth_cache = run_midas(frame_rgb)

            for i in range(len(sv_dets)):
                x1, y1, x2, y2 = sv_dets.xyxy[i].astype(int)
                x1 = np.clip(x1, 0, frame_w-1)
                y1 = np.clip(y1, 0, frame_h-1)
                x2 = np.clip(x2, 0, frame_w-1)
                y2 = np.clip(y2, 0, frame_h-1)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # ----- MiDaS depth sur ROI bbox -----
                midas_raw  = get_midas_depth_roi(midas_depth_cache, x1, y1, x2, y2)
                midas_m    = midas_to_meters(midas_raw) if midas_raw is not None else None

                # ----- Stereo depth via SLC -----
                # Utiliser les coords pixel converties en normalisé (valide YOLO et HSV)
                xmin_n = np.clip(x1 / frame_w, 0.02, 0.98)
                ymin_n = np.clip(y1 / frame_h, 0.02, 0.98)
                xmax_n = np.clip(x2 / frame_w, 0.02, 0.98)
                ymax_n = np.clip(y2 / frame_h, 0.02, 0.98)

                send_slc_roi(q_slc_cfg, xmin_n, ymin_n, xmax_n, ymax_n)
                slc_data  = q_slc.tryGet()   # ✅ tryGet = non-bloquant
                locs      = slc_data.getSpatialLocations() if slc_data else []
                stereo_m  = None
                if locs:
                    z = locs[0].spatialCoordinates.z / 1000.0
                    if z > 0.05:
                        stereo_m = z

                # ----- FUSION INTELLIGENTE -----
                # Règle : stereo prioritaire si valide, MiDaS en renfort ou fallback
                if stereo_m is not None and midas_m is not None:
                    # Les deux valides → fusion pondérée
                    depth_fused = STEREO_WEIGHT * stereo_m + MIDAS_WEIGHT * midas_m
                elif stereo_m is not None:
                    # Stereo seul (MiDaS indispo)
                    depth_fused = stereo_m
                elif midas_m is not None:
                    # MiDaS seul (stereo invalide : trop proche / pixels morts)
                    depth_fused = midas_m
                else:
                    # Aucun valide → garder dernière valeur connue
                    depth_fused = last_valid_depth

                depth_filtered = apply_ema(depth_fused)
                if depth_fused > 0:
                    last_valid_depth = depth_filtered

                # ----- MODE CALIBRATION -----
                if CALIBRATE_MODE and midas_raw is not None:
                    print(f"MiDaS raw={midas_raw:.3f} → {midas_m:.2f}m | Stereo={stereo_m}")

                # ----- DESSIN -----
                color = (0, 255, 0) if source == "yolo" else (0, 165, 255)  # vert=YOLO, orange=HSV
                cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), color, 2)
                cv2.circle(frame_rgb, (cx, cy), 5, (0, 0, 255), -1)

                label = f"{depth_filtered:.2f}m"
                cv2.putText(frame_rgb, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

                # Source de détection
                src_label = f"[{source.upper()}]"
                cv2.putText(frame_rgb, src_label, (x1, y2+18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                # Source depth
                if stereo_m and midas_m:
                    depth_src = "S+M"
                elif stereo_m:
                    depth_src = "Stereo"
                else:
                    depth_src = "MiDaS"
                cv2.putText(frame_rgb, depth_src, (x2+5, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,0), 1)

        cv2.imshow("OAK-D | YOLO+HSV+MiDaS+Stereo", frame_rgb)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()