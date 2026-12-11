"""
WiFi-strength AR for a Windows laptop (camera + ArUco markers + netsh).

Keys:  SPACE = drop a WiFi sphere in front of the camera | Z = undo sphere
       L = pause/resume data logging | V = start/stop video recording | Q = quit
Output: wifi_log_<time>.csv (data), wifi_ar_<time>.mp4 (video, when you press V)
"""
import csv, os, re, subprocess, sys, threading, time
from datetime import datetime
import cv2
import numpy as np
import config as C

# ======================= WiFi reading (Windows netsh) =======================
_latest = {"dbm": None, "pct": None}

def parse_netsh(text):
    """Return (dbm, pct); works on English and German Windows."""
    pct = dbm = None
    for line in text.splitlines():
        m = re.match(r"^\s*Signal\s*:\s*(\d+)\s*%", line)
        if m:
            pct = int(m.group(1))
        m = re.match(r"^\s*RSSI\s*:\s*(-?\d+)", line, re.I)
        if m:
            dbm = int(m.group(1))
    if dbm is None and pct is not None:
        dbm = pct / 2 - 100               # common Windows approximation
    return dbm, pct

def wifi_thread():
    while True:
        try:
            out = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True,
                                 text=True, encoding="utf-8", errors="ignore").stdout
            _latest["dbm"], _latest["pct"] = parse_netsh(out)
        except Exception:
            pass
        time.sleep(0.4)

def strength01(dbm):                       # same mapping as the iOS app
    return float(np.clip((dbm + 90) / 60, 0, 1))

def color_bgr(s):                          # red (weak) -> green (strong)
    hsv = np.uint8([[[int(s * 60), 255, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])

# ============================ camera model / pose ===========================
def load_intrinsics(w, h):
    if os.path.exists("camera_calib.npz"):
        d = np.load("camera_calib.npz")
        K, dist = d["K"].astype(float).copy(), d["dist"].astype(float)
        cw, ch = d["size"]
        K[0] *= w / cw; K[1] *= h / ch
        return K, dist, True
    f = (w / 2) / np.tan(np.radians(C.ASSUMED_HFOV_DEG) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]]), np.zeros(5), False

_DIC = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_DET = cv2.aruco.ArucoDetector(_DIC, cv2.aruco.DetectorParameters())

def marker_object_points(cx, cy, s):
    """3D corners (TL, TR, BR, BL) of a marker lying in the Z=0 plane, X right, Y up."""
    h = s / 2
    return np.array([[cx - h, cy + h, 0], [cx + h, cy + h, 0],
                     [cx + h, cy - h, 0], [cx - h, cy - h, 0]], np.float32)

def estimate_pose(gray, K, dist):
    corners, ids, _ = _DET.detectMarkers(gray)
    if ids is None:
        return None
    obj, img, used = [], [], []
    for c, i in zip(corners, ids.ravel()):
        if int(i) in C.MARKERS:
            obj.append(marker_object_points(*C.MARKERS[int(i)], C.MARKER_SIZE))
            img.append(c.reshape(4, 2)); used.append(int(i))
    if not used:
        return None
    obj = np.concatenate(obj); img = np.concatenate(img).astype(np.float32)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)       # polish the IPPE solution
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))
    R, _ = cv2.Rodrigues(rvec)
    cam = (-R.T @ tvec).ravel()            # camera position in marker-plane coordinates
    if cam[2] <= 0 or err > C.MAX_REPROJ_PX:
        return None
    return dict(rvec=rvec, tvec=tvec, R=R, cam=cam, forward=R[2, :].copy(), ids=used,
                err=err, corners=corners, all_ids=ids)

# ================================ drawing ===================================
def draw_spheres(frame, spheres, pose, K, dist):
    R, t = pose["R"], pose["tvec"].ravel()
    items = []
    for P, d in spheres:
        pc = R @ P + t
        if pc[2] > 0.05:
            items.append((pc[2], P, d))
    for depth, P, d in sorted(items, key=lambda a: -a[0]):          # far first
        pt, _ = cv2.projectPoints(P.reshape(1, 3), pose["rvec"], pose["tvec"], K, dist)
        x, y = pt.ravel()
        if not (-300 < x < frame.shape[1] + 300 and -300 < y < frame.shape[0] + 300):
            continue
        r = int(np.clip(K[0, 0] * C.SPHERE_RADIUS / depth, 4, 250))
        col = color_bgr(strength01(d))
        ov = frame.copy()
        cv2.circle(ov, (int(x), int(y)), r, col, -1, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)
        cv2.circle(frame, (int(x - r * 0.3), int(y - r * 0.3)), max(2, r // 5), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (int(x), int(y)), r, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{d:.0f} dBm", (int(x) - 30, int(y) - r - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

def draw_map(samples, cam, size=640):
    """Top-down map in marker-plane coordinates (X right, Y up). samples = [(x,y,z,dbm)]."""
    img = np.full((size, size, 3), 30, np.uint8)
    xs = [p[0] for p in C.MARKERS.values()] + [s[0] for s in samples]
    ys = [p[1] for p in C.MARKERS.values()] + [s[1] for s in samples]
    if C.ROUTER_POS:
        xs.append(C.ROUTER_POS[0]); ys.append(C.ROUTER_POS[1])
    if cam is not None:
        xs.append(cam[0]); ys.append(cam[1])
    x0, x1, y0, y1 = min(xs) - .4, max(xs) + .4, min(ys) - .4, max(ys) + .4
    sc = (size - 60) / max(x1 - x0, y1 - y0, 1.0)
    P = lambda x, y: (int(30 + (x - x0) * sc), int(size - 30 - (y - y0) * sc))
    for (mx, my) in C.MARKERS.values():
        h = C.MARKER_SIZE / 2
        cv2.rectangle(img, P(mx - h, my + h), P(mx + h, my - h), (140, 140, 140), -1)
    for x, y, z, d in samples:
        cv2.circle(img, P(x, y), 5, color_bgr(strength01(d)), -1, cv2.LINE_AA)
    if C.ROUTER_POS:
        px, py = P(C.ROUTER_POS[0], C.ROUTER_POS[1])
        cv2.drawMarker(img, (px, py), (255, 160, 0), cv2.MARKER_TRIANGLE_UP, 22, 3)
        cv2.putText(img, "router", (px + 12, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 160, 0), 1)
    if cam is not None:
        cv2.drawMarker(img, P(cam[0], cam[1]), (255, 255, 255), cv2.MARKER_CROSS, 22, 2)
    cv2.putText(img, "top-down map (red weak -> green strong)", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    return img

# ================================= main =====================================
def main():
    threading.Thread(target=wifi_thread, daemon=True).start()
    cap = cv2.VideoCapture(C.CAM_INDEX, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(C.CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, C.FRAME_W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, C.FRAME_H)
    if not cap.isOpened():
        sys.exit("Camera not found - change CAM_INDEX in config.py")
    for _ in range(30):                                   # warm-up
        ok, frame = cap.read()
        if ok:
            break
    if not ok:
        sys.exit("Camera gives no image")
    h, w = frame.shape[:2]
    K, dist, calibrated = load_intrinsics(w, h)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_name = f"wifi_log_{stamp}.csv"
    logf = open(log_name, "w", newline="")
    wr = csv.writer(logf)
    wr.writerow(["t_s", "x_m", "y_m", "z_m", "dbm", "pct", "n_markers", "reproj_px"])
    print("logging to", log_name)

    spheres, samples = [], []
    logging_on, writer, last_log, fps = True, None, 0.0, 25.0
    t_start = tprev = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time(); fps = 0.9 * fps + 0.1 / max(now - tprev, 1e-3); tprev = now
        pose = estimate_pose(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), K, dist)
        dbm, pct = _latest["dbm"], _latest["pct"]

        cam = None
        if pose:
            cam = pose["cam"]
            cv2.aruco.drawDetectedMarkers(frame, pose["corners"], pose["all_ids"])
            cv2.drawFrameAxes(frame, K, dist, pose["rvec"], pose["tvec"], 0.1)
            draw_spheres(frame, spheres, pose, K, dist)
            if logging_on and dbm is not None and now - last_log >= C.LOG_INTERVAL:
                wr.writerow([f"{now - t_start:.2f}", *[f"{v:.4f}" for v in cam], dbm, pct,
                             len(pose["ids"]), f"{pose['err']:.2f}"])
                logf.flush(); samples.append((*cam, dbm)); last_log = now

        # HUD
        cv2.rectangle(frame, (8, 8), (470, 118), (0, 0, 0), -1)
        wl = "WiFi: waiting..." if dbm is None else f"WiFi: {dbm:.0f} dBm  ({strength01(dbm)*100:.0f} %)"
        cv2.putText(frame, wl, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if pose:
            t = f"pos x={cam[0]:.2f} y={cam[1]:.2f} z={cam[2]:.2f} m  [{len(pose['ids'])} markers]"
            cv2.putText(frame, t, (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        else:
            cv2.putText(frame, "no markers visible - no position", (16, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
        st = f"LOG {'ON' if logging_on else 'OFF'}   REC {'ON' if writer else 'OFF'}   spheres {len(spheres)}"
        cv2.putText(frame, st, (16, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        if not calibrated:
            cv2.putText(frame, "camera not calibrated (approximate)", (16, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)

        if writer:
            writer.write(frame)
        cv2.imshow("WiFi AR", frame)
        cv2.imshow("WiFi map", draw_map(samples, cam))

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" ") and pose and dbm is not None:
            spheres.append((pose["cam"] + C.SPHERE_OFFSET * pose["forward"], dbm))
        elif k == ord("z") and spheres:
            spheres.pop()
        elif k == ord("l"):
            logging_on = not logging_on
        elif k == ord("v"):
            if writer:
                writer.release(); writer = None; print("video saved")
            else:
                vname = f"wifi_ar_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
                writer = cv2.VideoWriter(vname, cv2.VideoWriter_fourcc(*"mp4v"), max(5.0, round(fps)), (w, h))
                print("recording", vname)
    if writer:
        writer.release()
    logf.close(); cap.release(); cv2.destroyAllWindows()
    print("data saved in", log_name)

if __name__ == "__main__":
    main()
