"""probe_camera.py

Simple helper to probe camera indices and common OpenCV backends on Windows.
Run this locally in PowerShell to see which indices/backends OpenCV can open.
"""
import sys
from pathlib import Path

try:
    import cv2
except Exception:
    print("OpenCV (cv2) is not installed in this Python environment.")
    print("Install dependencies: python -m pip install -r requirements.txt")
    sys.exit(1)


def probe(max_index=6):
    backends = []
    if hasattr(cv2, 'CAP_DSHOW'):
        backends.append(('DirectShow', cv2.CAP_DSHOW))
    if hasattr(cv2, 'CAP_MSMF'):
        backends.append(('MSMF', cv2.CAP_MSMF))
    backends.append(('Default', None))

    available = []
    for backend_name, backend_flag in backends:
        print(f"Trying backend: {backend_name}")
        for i in range(max_index + 1):
            try:
                if backend_flag is None:
                    cap = cv2.VideoCapture(i)
                else:
                    cap = cv2.VideoCapture(i, backend_flag)
                opened = cap.isOpened()
                print(f"  Index {i}: opened={opened}")
                if opened:
                    # try to grab a frame to be sure
                    ret, _ = cap.read()
                    print(f"    read_frame={ret}")
                    available.append((backend_name, i))
                    cap.release()
            except Exception as e:
                print(f"    Index {i} raised: {e}")
                continue

    return available


if __name__ == '__main__':
    print("Probe started. This must be run locally on your laptop (PowerShell).")
    result = probe(6)
    if result:
        print("Available cameras:")
        for backend, idx in result:
            print(f" - backend={backend}, index={idx}")
    else:
        print("No camera was opened by OpenCV.")
        print("Troubleshooting: check Windows Camera app, Device Manager, Privacy settings, and ensure no other app is using the camera.")
