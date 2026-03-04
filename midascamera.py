import cv2
import torch
from ultralytics import YOLO
import numpy as np
from scipy.interpolate import RectBivariateSpline
from collections import deque

# -----------------------------
# Charger YOLOv8 ONNX (détection balle)
# -----------------------------
yolo_model = YOLO("best.onnx")

# -----------------------------
# Charger MiDaS Small (profondeur)
# -----------------------------
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=True)
midas.to("cpu")
midas.eval()

midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform

# -----------------------------
# Paramètres filtrage EMA et calibration
# -----------------------------
alpha = 0.2          # EMA smoothing
previous_depth = 0.0
depth_history = deque(maxlen=3)  # moyenne sur 3 frames

scale_factor = 1.4  # ajuster selon calibration
offset = 0.2         # ajuster selon calibration

# -----------------------------
# Fonctions utiles
# -----------------------------
def apply_ema_filter(current_depth):
    global previous_depth
    filtered_depth = alpha * current_depth + (1 - alpha) * previous_depth
    previous_depth = filtered_depth
    return filtered_depth

def depth_to_distance(depth_value):
    # Conversion MiDaS relative -> distance calibrée
    return depth_value * scale_factor + offset

# -----------------------------
# Capture vidéo
# -----------------------------
cap = cv2.VideoCapture(0)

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
        boxes = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        det = boxes[np.argmax(confs)]  # bbox avec la meilleure confiance
        x1, y1, x2, y2 = det
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
        cv2.circle(frame, (cx, cy), 5, (0,0,255), -1)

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
        depth_norm = cv2.normalize(depth_map, None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)

        h, w = depth_norm.shape
        # spline pour interpolation précise
        spline = RectBivariateSpline(np.arange(h), np.arange(w), depth_norm)

        # Moyenne sur patch 5x5 autour du centre
        patch_size = 2
        x_min, x_max = max(cx-patch_size,0), min(cx+patch_size,w-1)
        y_min, y_max = max(cy-patch_size,0), min(cy+patch_size,h-1)
        patch_vals = depth_norm[y_min:y_max+1, x_min:x_max+1]
        depth_point = np.mean(patch_vals)

        # -----------------------------
        # Filtrage EMA + conversion distance calibrée
        # -----------------------------
        depth_history.append(depth_point)
        depth_avg = np.mean(depth_history)
        depth_filtered = apply_ema_filter(depth_avg)
        distance_m = depth_to_distance(depth_filtered)

        cv2.putText(frame, f"Ball Depth: {distance_m:.2f} m", (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Ball Depth Estimation", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()