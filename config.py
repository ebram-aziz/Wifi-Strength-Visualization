"""Edit this file for your own setup. Lengths are in METERS."""

# ---- camera -------------------------------------------------------------
CAM_INDEX = 1
FRAME_W, FRAME_H = 1280, 720
ASSUMED_HFOV_DEG = 70         

MARKER_SIZE = 0.146


MARKERS = {
    0: (0.00, 0.00),
    1: (0.60, 0.00),
    2: (1.20, 0.00),
    3: (0.00, 0.60),
    4: (0.60, 0.60),
    5: (1.20, 0.60),
}

ROUTER_POS = None            

LOG_INTERVAL = 0.5            
SPHERE_OFFSET = 0.25          
SPHERE_RADIUS = 0.025         
MAX_REPROJ_PX = 4.0           


CHECKER_PATTERN = (9, 6)
CHECKER_SQUARE = 0.025  
