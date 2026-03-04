import cv2
import torch
from ultralytics import YOLO
import numpy as np
from collections import deque
from scipy.interpolate import RectBivariateSpline
import supervision as sv

# -----------------------------
# Paramètres YOLO & MiDaS
# -----------------------------
yolo_model_path = "best.onnx"  # chemin vers ton modèle YOLOv8
yolo_model = YOLO(yolo_model_path)

midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=True)
midas.to("cpu").eval()
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform

# -----------------------------
# Paramètres profondeur + EMA + calibration
# -----------------------------
alpha = 0.2          # EMA smoothing
scale_factor = 1.4  # calibration empirique
offset = 0.2
tracker_depth_history = {}  # {tracker_id: deque(maxlen=3)}
previous_depth_global = 0.0

def apply_ema_filter(current_depth, previous_depth):
    return alpha * current_depth + (1 - alpha) * previous_depth

def depth_to_distance(depth_value):
    return depth_value * scale_factor + offset

# -----------------------------
# Initialisation ByteTrack + annotators
# -----------------------------
byte_tracker = sv.ByteTrack()
heat_map_annotator = sv.HeatMapAnnotator(radius=25)
label_annotator = sv.LabelAnnotator()

# -----------------------------
# Choix source vidéo
# -----------------------------
use_webcam = True      # mettre False si vidéo
video_path = ""        # chemin vidéo si use_webcam=False
cap = cv2.VideoCapture(0 if use_webcam else video_path)
fps = int(cap.get(cv2.CAP_PROP_FPS)) if not use_webcam else 30
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Optionnel : sortie vidéo
out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

# -----------------------------
# Boucle principale
# -----------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # -----------------------------
    # Détection YOLO
    # -----------------------------
    results = yolo_model.predict(img_rgb)[0]

    if results.boxes is not None and len(results.boxes) > 0:
        # Conversion pour Supervision
        detections = sv.Detections.from_ultralytics(results)
        detections = byte_tracker.update_with_detections(detections)

        # -----------------------------
        # Prédiction MiDaS
        # -----------------------------
        imgbatch = transform(img_rgb).to("cpu")
        with torch.no_grad():
            prediction = midas(imgbatch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode='bicubic',
                align_corners=False
            ).squeeze()
        depth_map = prediction.cpu().numpy()
        depth_norm = cv2.normalize(depth_map, None, 0,1, cv2.NORM_MINMAX, cv2.CV_32F)
        h, w = depth_norm.shape
        spline = RectBivariateSpline(np.arange(h), np.arange(w), depth_norm)

        # -----------------------------
        # Boucle sur chaque balle trackée
        # -----------------------------
        for bbox, tracker_id in zip(detections.xyxy, detections.tracker_id):
            x1, y1, x2, y2 = bbox
            cx, cy = int((x1+x2)/2), int((y1+y2)/2)

            # Patch 5x5 autour du centre
            patch_size = 2
            x_min, x_max = max(cx-patch_size, 0), min(cx+patch_size, w-1)
            y_min, y_max = max(cy-patch_size, 0), min(cy+patch_size, h-1)
            patch_vals = depth_norm[y_min:y_max+1, x_min:x_max+1]
            depth_point = np.mean(patch_vals)

            # Historique par tracker_id
            if tracker_id not in tracker_depth_history:
                tracker_depth_history[tracker_id] = deque(maxlen=3)
            tracker_depth_history[tracker_id].append(depth_point)
            depth_avg = np.mean(tracker_depth_history[tracker_id])

            # EMA global
            depth_filtered = apply_ema_filter(depth_avg, previous_depth_global)
            previous_depth_global = depth_filtered
            distance_m = depth_to_distance(depth_filtered)

            # Annotation bbox + centre + profondeur
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)
            cv2.putText(frame, f"Ball {tracker_id} Depth: {distance_m:.2f} m",
                        (int(x1), int(y1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        # Heatmap et labels
        annotated_frame = heat_map_annotator.annotate(frame.copy(), detections)
        labels = [f"#{tid}" for tid in detections.tracker_id]
        label_annotator.annotate(annotated_frame, detections, labels)

    else:
        annotated_frame = frame.copy()

    # Affichage + sortie vidéo
    cv2.imshow("Ball Depth Estimation + Tracking", annotated_frame)
    out.write(annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()