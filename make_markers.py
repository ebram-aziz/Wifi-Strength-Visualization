"""Creates markers_print.pdf (one ArUco marker per A4 page) and checkerboard.png."""
import cv2, numpy as np
from PIL import Image
import config as C

DPI = 150
W, H = int(8.27 * DPI), int(11.69 * DPI)            # A4
dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
side = int(round(C.MARKER_SIZE / 0.0254 * DPI))
assert side < W - 100, "MARKER_SIZE too large for an A4 page"

pages = []
for i in sorted(C.MARKERS):
    page = np.full((H, W), 255, np.uint8)
    m = cv2.aruco.generateImageMarker(dic, i, side)
    y0, x0 = (H - side) // 2, (W - side) // 2
    page[y0:y0 + side, x0:x0 + side] = m
    cv2.putText(page, f"ID {i}  (keep this text upright)", (x0, y0 + side + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    pages.append(Image.fromarray(page))
pages[0].save("markers_print.pdf", save_all=True, append_images=pages[1:], resolution=DPI)
print(f"markers_print.pdf written: {len(pages)} pages. Print at 100 % / 'Actual size'.")

# checkerboard: (cols+1) x (rows+1) squares
cols, rows = C.CHECKER_PATTERN[0] + 1, C.CHECKER_PATTERN[1] + 1
sq = 120
board = np.full((rows * sq + 2 * sq, cols * sq + 2 * sq), 255, np.uint8)
for r in range(rows):
    for c in range(cols):
        if (r + c) % 2 == 0:
            board[sq + r * sq: sq + (r + 1) * sq, sq + c * sq: sq + (c + 1) * sq] = 0
cv2.imwrite("checkerboard.png", board)
print("checkerboard.png written (show it on a tablet or print it; measure one square!).")
