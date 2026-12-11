WiFi AR (Windows, Python)
1. pip install opencv-python numpy pillow matplotlib
2. Edit config.py (MARKER_SIZE, MARKERS, ROUTER_POS)
3. python make_markers.py        -> print markers_print.pdf at 100 %
4. (optional) python calibrate_camera.py
5. python wifi_ar3d.py           -> data: wifi_log_*.csv, video: press V
6. python analyze_pathloss.py    -> pathloss_fit.png
