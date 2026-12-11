"""Edit this file for your own setup. Lengths are in METERS."""

# ---- camera -------------------------------------------------------------
CAM_INDEX = 1
FRAME_W, FRAME_H = 1280, 720
ASSUMED_HFOV_DEG = 70         # only used if you have NOT run calibrate_camera.py

# ---- ArUco markers (print them with make_markers.py) ----------------------
# Measure the printed BLACK square with a ruler and enter its side length here:
MARKER_SIZE = 0.146

# Centre of every marker in plane coordinates:
#   X = to the right, Y = up, as seen when you stand in front of the markers.
#   Z (not listed here) points out of the plane towards you.
# All pages must be stuck on the SAME flat surface (wall or floor), text upright.
MARKERS = {
    0: (0.00, 0.00),
    1: (0.60, 0.00),
    2: (1.20, 0.00),
    3: (0.00, 0.60),
    4: (0.60, 0.60),
    5: (1.20, 0.60),
}

# ---- router position in the same coordinates (x, y, z) or None ------------
ROUTER_POS = None             # e.g. (2.5, 1.0, 0.8)

# ---- behaviour ------------------------------------------------------------
LOG_INTERVAL = 0.5            # seconds between logged samples
SPHERE_OFFSET = 0.25          # sphere is drawn this far in front of the camera when you press SPACE
SPHERE_RADIUS = 0.025         # drawn sphere radius in meters
MAX_REPROJ_PX = 4.0           # reject poses that fit the detected corners worse than this

# ---- checkerboard for calibrate_camera.py --------------------------------
CHECKER_PATTERN = (9, 6)      # inner corners
CHECKER_SQUARE = 0.025        # side of one square in meters (measure it on your screen/print!)
