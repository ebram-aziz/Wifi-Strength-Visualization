"""One-time camera calibration. Press C to capture a view (need ~15-20 different views), Q to finish."""
import os, sys
import cv2, numpy as np
import config as C

P = C.CHECKER_PATTERN
objp = np.zeros((P[0] * P[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:P[0], 0:P[1]].T.reshape(-1, 2) * C.CHECKER_SQUARE

cap = cv2.VideoCapture(C.CAM_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(C.CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_H)
if not cap.isOpened():
    sys.exit("Camera not found - check CAM_INDEX in config.py")

obj_pts, img_pts, size = [], [], None
while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY); size = gray.shape[::-1]
    found, corners = cv2.findChessboardCorners(
        gray, P, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    view = frame.copy()
    if found:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        cv2.drawChessboardCorners(view, P, corners, found)
    cv2.putText(view, f"captured {len(obj_pts)}  |  C = capture, Q = finish", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if found else (0, 0, 255), 2)
    cv2.imshow("calibration", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("c") and found:
        obj_pts.append(objp); img_pts.append(corners)
    if k == ord("q"):
        break
cap.release(); cv2.destroyAllWindows()

if len(obj_pts) < 8:
    sys.exit("Need at least 8 captured views (15-20 is better).")
rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
np.savez("camera_calib.npz", K=K, dist=dist, size=np.array(size))
print(f"Saved camera_calib.npz   RMS reprojection error: {rms:.2f} px (below ~1 px is good)")
