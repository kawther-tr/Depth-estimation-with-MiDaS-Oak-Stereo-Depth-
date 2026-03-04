"""
Script de calibration MiDaS
----------------------------
Place le ball à des distances connues et appuie sur ESPACE pour enregistrer.
Le script calcule automatiquement les constantes A et B.

Distances à tester : 0.5m, 1.0m, 1.5m, 2.0m, 3.0m, 4.0m, 5.0m
"""
import cv2
import depthai as dai
import numpy as np
import torch
from scipy.interpolate import RectBivariateSpline

BLOB_PATH = "best.blob"

# ============================================================
# MiDaS
# ============================================================
print("Chargement MiDaS...")
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", pretrained=True)
midas.to("cpu").eval()
transform = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform
print("MiDaS prêt.")

# ============================================================
# Pipeline
# ============================================================
def create_pipeline():
    pipeline = dai.Pipeline()
    cam = pipeline.createColorCamera()
    cam.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    cam.setPreviewSize(640, 640)
    cam.setInterleaved(False)
    cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    cam.setFps(15)

    xout_rgb = pipeline.createXLinkOut()
    xout_rgb.setStreamName("rgb")
    cam.preview.link(xout_rgb.input)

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
# Calibration data
# ============================================================
distances_reelles = [0.5, 1.0, 1.5, 2.0, 3.0]
mesures = []   # (distance_reelle, midas_raw)
current_idx = 0

def get_midas_raw(frame, cx, cy, ps=5):
    img_rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    batch      = transform(img_rgb).to("cpu")
    with torch.no_grad():
        pred = midas(batch)
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=frame.shape[:2],
            mode='bicubic', align_corners=False
        ).squeeze()
    depth_np   = pred.cpu().numpy()
    depth_norm = cv2.normalize(depth_np, None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)
    h, w = depth_norm.shape
    xm = np.clip([cx-ps, cx+ps], 0, w-1)
    ym = np.clip([cy-ps, cy+ps], 0, h-1)
    patch = depth_norm[ym[0]:ym[1]+1, xm[0]:xm[1]+1]
    return float(np.mean(patch)), depth_norm

def fit_model(mesures):
    """
    Ajuste A et B dans : distance = A / (midas_val + B)
    En prenant le log : log(dist) = log(A) - log(val + B)
    On utilise une régression non-linéaire simple.
    """
    from scipy.optimize import curve_fit
    vals  = np.array([m[1] for m in mesures])
    dists = np.array([m[0] for m in mesures])

    def model(v, A, B):
        return A / (v + B)

    try:
        popt, _ = curve_fit(model, vals, dists, p0=[3.5, 0.15], maxfev=5000)
        A, B = popt
        return A, B
    except Exception as e:
        print(f"Erreur fit: {e}")
        return None, None

# ============================================================
# Run
# ============================================================
pipeline = create_pipeline()

with dai.Device(pipeline) as device:
    q_rgb = device.getOutputQueue("rgb", maxSize=1, blocking=False)
    q_nn  = device.getOutputQueue("nn",  maxSize=1, blocking=False)

    cv2.namedWindow("Calibration MiDaS", cv2.WINDOW_NORMAL)
    print("\n=== MODE CALIBRATION ===")
    print(f"Place le ball à {distances_reelles[0]}m puis appuie sur ESPACE")

    while True:
        frame      = q_rgb.get().getCvFrame()
        detections = q_nn.get().detections
        h, w       = frame.shape[:2]

        cx, cy = w//2, h//2  # centre par défaut
        midas_raw = None

        if detections:
            det = max(detections, key=lambda d: d.confidence)
            x1  = int(det.xmin * w);  y1 = int(det.ymin * h)
            x2  = int(det.xmax * w);  y2 = int(det.ymax * h)
            cx  = (x1 + x2) // 2;    cy = (y1 + y2) // 2

            midas_raw, depth_norm = get_midas_raw(frame, cx, cy)

            # Estimation avec constantes actuelles (A=3.5, B=0.15)
            est = 3.5 / (midas_raw + 0.15)

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.circle(frame, (cx,cy), 6, (0,0,255), -1)
            cv2.putText(frame, f"MiDaS raw: {midas_raw:.4f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.putText(frame, f"Estimation: {est:.2f}m", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        # Instructions
        if current_idx < len(distances_reelles):
            msg = f"[{len(mesures)}/{len(distances_reelles)}] Ball a {distances_reelles[current_idx]}m → ESPACE pour enregistrer"
        else:
            msg = "Calibration complete! Appuie sur ENTREE pour calculer A et B"

        cv2.putText(frame, msg, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        # Mesures enregistrées
        for j, (d_r, m_r) in enumerate(mesures):
            cv2.putText(frame, f"  {d_r}m → raw={m_r:.4f}",
                        (10, 130 + j*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

        cv2.imshow("Calibration MiDaS", frame)
        key = cv2.waitKey(1) & 0xFF

        # ESPACE → enregistrer mesure
        if key == ord(' ') and midas_raw is not None and current_idx < len(distances_reelles):
            d_r = distances_reelles[current_idx]
            mesures.append((d_r, midas_raw))
            print(f"✅ Enregistré : {d_r}m → MiDaS raw={midas_raw:.4f}")
            current_idx += 1
            if current_idx < len(distances_reelles):
                print(f"→ Place le ball à {distances_reelles[current_idx]}m puis appuie sur ESPACE")
            else:
                print("→ Toutes les distances enregistrées ! Appuie sur ENTREE")

        # ENTREE → calculer A et B
        elif key == 13 and len(mesures) >= 3:
            A, B = fit_model(mesures)
            if A and B:
                print("\n" + "="*50)
                print(f"✅ CONSTANTES CALCULÉES :")
                print(f"   MIDAS_A = {A:.4f}")
                print(f"   MIDAS_B = {B:.4f}")
                print(f"   Formule : distance = {A:.4f} / (midas_val + {B:.4f})")
                print("="*50)
                print("\nVérification :")
                for d_r, m_r in mesures:
                    est = A / (m_r + B)
                    err = abs(est - d_r)
                    print(f"  {d_r}m → estimé {est:.2f}m (erreur {err:.2f}m)")

        elif key == ord('q'):
            break

cv2.destroyAllWindows()