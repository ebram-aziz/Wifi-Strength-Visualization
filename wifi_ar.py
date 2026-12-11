"""
WiFi-strength AR overlay for Windows: Canon camera + laptop WiFi adapter.
Controls:  SPACE = drop marker | Z = undo | S = save CSV | Q = quit
Install:   pip install opencv-python numpy
"""
import re, subprocess, threading, time, csv, sys
import cv2
import numpy as np

CAM_INDEX = 1       # try 1, 2 ... if the Canon is not picked up
FRAME_W, FRAME_H = 1280, 720

# ---------- WiFi reading -------------------------------------------------
_latest = {"dbm": None, "pct": None}

def parse_netsh(text):
    """Return (dbm, pct). Works on English and German Windows."""
    pct = dbm = None
    for line in text.splitlines():
        m = re.match(r"^\s*Signal\s*:\s*(\d+)\s*%", line)
        if m:
            pct = int(m.group(1))
        m = re.match(r"^\s*RSSI\s*:\s*(-?\d+)", line, re.I)
        if m:
            dbm = int(m.group(1))
    if dbm is None and pct is not None:
        dbm = pct / 2 - 100          # common Windows approximation
    return dbm, pct

def wifi_thread():
    while True:
        try:
            out = subprocess.run(["netsh", "wlan", "show", "interfaces"],
                                 capture_output=True, text=True,
                                 encoding="utf-8", errors="ignore").stdout
            _latest["dbm"], _latest["pct"] = parse_netsh(out)
        except Exception:
            pass
        time.sleep(0.5)

def strength01(dbm):             # same mapping as the iOS app: -90 dBm -> 0, -30 dBm -> 1
    return float(np.clip((dbm + 90) / 60, 0, 1))

def color_bgr(s):                # red (weak) -> green (strong)
    hsv = np.uint8([[[int(s * 60), 255, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])

# ---------- main loop ----------------------------------------------------
def main():
    threading.Thread(target=wifi_thread, daemon=True).start()
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        sys.exit("Camera not found. Start EOS Webcam Utility or change CAM_INDEX.")

    markers = []                 # each: [x, y, dbm]
    prev = None
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = np.float32(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if prev is not None and prev.shape == gray.shape:
            # estimate how the scene slid between frames; slide markers with it
            (dx, dy), resp = cv2.phaseCorrelate(prev, gray)
            if resp > 0.05:
                for m in markers:
                    m[0] += dx; m[1] += dy
        prev = gray

        dbm = _latest["dbm"]
        h, w = frame.shape[:2]
        for x, y, d in markers:
            if 0 <= x < w and 0 <= y < h:
                c = color_bgr(strength01(d))
                cv2.circle(frame, (int(x), int(y)), 18, c, -1)
                cv2.putText(frame, f"{d:.0f} dBm", (int(x) - 35, int(y) - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)

        label = "WiFi: waiting..." if dbm is None else \
            f"WiFi: {dbm:.0f} dBm ({strength01(dbm)*100:.0f}%)"
        cv2.rectangle(frame, (10, 10), (330, 50), (0, 0, 0), -1)
        cv2.putText(frame, label, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("WiFi AR", frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" ") and dbm is not None:
            markers.append([w / 2, h / 2, dbm])      # drop at image centre
        if k == ord("z") and markers:
            markers.pop()
        if k == ord("s"):
            with open("wifi_markers.csv", "w", newline="") as f:
                wr = csv.writer(f); wr.writerow(["x_px", "y_px", "dbm"])
                wr.writerows(markers)
            print("saved wifi_markers.csv")
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
