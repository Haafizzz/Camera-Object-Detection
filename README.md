# CameraDetector

Lightweight real-time camera detector using Ultralytics YOLOv8n.

Quick start (Windows PowerShell):

1. Create and activate a virtualenv (recommended):

```
python -m venv venv; .\venv\Scripts\Activate.ps1
```

2. Install requirements:

```
python -m pip install -r requirements.txt
```

3. Run the detector (CPU):

```
python CameraDetector.py --device cpu --imgsz 480 --conf 0.25 --skip 1
```

Options:
- `--device`: `cpu` or `cuda` (use `cuda` only if you have a compatible GPU and torch built with CUDA)
- `--imgsz`: 320, 480, or 640. Smaller sizes -> faster on CPU.
- `--skip`: skip N frames between inferences to improve apparent FPS.
- `--save`: save a snapshot when detections are present.

Tips for CPU-only laptops:
- Use `--imgsz 320` or `480` and `--skip 1` or higher to reduce CPU load.
- Close other heavy apps; run on AC power.
