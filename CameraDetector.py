"""
CameraDetector.py

Lightweight real-time camera detector using Ultralytics YOLOv8n.

Features:
- Uses the small `yolov8n` model for good speed on CPU laptops
- Command-line options for device, confidence threshold, image size, frame skipping
- Draws boxes+labels, shows FPS, can save snapshots

Notes:
- On first run the model weights will be downloaded automatically by ultralytics.
- For best performance on a CPU-only laptop: keep --imgsz small (320 or 480) and use --skip to skip frames.
"""

import argparse
import time
from pathlib import Path
import sys

import cv2
import numpy as np

try:
	from ultralytics import YOLO
except Exception as e:
	print("Error importing ultralytics. Make sure you've installed requirements (`pip install -r requirements.txt`).")
	raise


def draw_boxes(frame, boxes, scores, classes, names, color=(0, 255, 0)):
	for xyxy, conf, cls in zip(boxes, scores, classes):
		x1, y1, x2, y2 = map(int, xyxy)
		label = f"{names.get(int(cls), str(int(cls)))} {conf:.2f}"
		cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
		# text background
		(tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
		cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
		cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def parse_args():
	parser = argparse.ArgumentParser(description="Lightweight YOLO camera detector (yolov8n)")
	parser.add_argument("--device", default="cpu", help="Device to run on: cpu or cuda (default: cpu)")
	parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
	parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (320,480,640). Smaller -> faster")
	parser.add_argument("--skip", type=int, default=0, help="Skip N frames between inferences to improve speed")
	parser.add_argument("--save", action="store_true", help="Save snapshots when detection occurs")
	parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
	parser.add_argument("--weights", default="yolov8n.pt", help="Model weights (default yolov8n.pt)")
	return parser.parse_args()


def main():
	args = parse_args()
	out_dir = Path.cwd() / "snapshots"
	out_dir.mkdir(exist_ok=True)

	print(f"Loading model {args.weights} on {args.device} (imgsz={args.imgsz}, conf={args.conf})...")
	model = YOLO(args.weights)

	# Try to resolve device automatically when user asked for cuda
	device = args.device
	if device != "cpu":
		# ultralytics accepts 'cuda' or 'cpu'
		device = device

	# Auto-probe for a working camera if the provided index fails
	def probe_camera(preferred_index=None, max_index=6):
		"""Try several backends and indices to find a working camera on Windows.

		Returns a tuple (cap, index, backend_name) where cap is an opened VideoCapture
		or (None, None, None) if none found.
		"""
		backends = []
		# Try DirectShow first, then MSMF, then default
		if hasattr(cv2, 'CAP_DSHOW'):
			backends.append(('DirectShow', cv2.CAP_DSHOW))
		if hasattr(cv2, 'CAP_MSMF'):
			backends.append(('MSMF', cv2.CAP_MSMF))
		backends.append(('Default', 0))

		indices = list(range(0, max_index + 1))
		if preferred_index is not None and preferred_index in indices:
			indices.remove(preferred_index)
			indices.insert(0, preferred_index)

		for backend_name, backend_flag in backends:
			for idx in indices:
				try:
					if backend_name == 'Default':
						cap = cv2.VideoCapture(idx)
					else:
						cap = cv2.VideoCapture(idx, backend_flag)
					if cap is None:
						continue
					if cap.isOpened():
						print(f"Opened camera index {idx} with backend {backend_name}")
						return cap, idx, backend_name
					else:
						cap.release()
				except Exception:
					# ignore and try next
					continue
		return None, None, None

	cap, used_index, used_backend = probe_camera(preferred_index=args.camera)
	if cap is None:
		print(f"Cannot open any camera (tried indices 0..6). Check camera drivers, Windows Privacy settings, or try a different index/backends.")
		sys.exit(1)

	frame_id = 0
	fps = 0.0
	t0 = time.time()
	saved_count = 0

	try:
		while True:
			ret, frame = cap.read()
			if not ret:
				print("Failed reading frame from camera; exiting")
				break

			frame_id += 1

			# Optionally skip frames to improve apparent FPS
			if args.skip and (frame_id % (args.skip + 1) != 1):
				# still show the frame but without running inference
				cv2.imshow("CameraDetector", frame)
				if cv2.waitKey(1) & 0xFF == ord("q"):
					break
				continue

			t_infer_start = time.time()
			# Run inference on the BGR frame (Ultralytics accepts numpy array)
			results = model(frame, device=device, imgsz=args.imgsz, conf=args.conf)[0]

			boxes = []
			scores = []
			classes = []

			if hasattr(results, "boxes") and results.boxes is not None:
				for box in results.boxes:
					xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], 'cpu') else box.xyxy[0].numpy()
					conf = float(box.conf[0]) if hasattr(box, 'conf') else float(box.conf)
					cls = int(box.cls[0]) if hasattr(box, 'cls') else int(box.cls)
					boxes.append(xyxy)
					scores.append(conf)
					classes.append(cls)

			# Draw
			names = getattr(model, "names", {})
			draw_boxes(frame, boxes, scores, classes, names)

			t_infer_end = time.time()
			# compute simple FPS measurement
			fps = 0.9 * fps + 0.1 * (1.0 / (t_infer_end - t_infer_start)) if fps else (1.0 / (t_infer_end - t_infer_start))

			cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

			cv2.imshow("CameraDetector", frame)

			# Save snapshot if requested and detections present
			if args.save and boxes:
				p = out_dir / f"snapshot_{saved_count:03d}.jpg"
				cv2.imwrite(str(p), frame)
				saved_count += 1

			key = cv2.waitKey(1) & 0xFF
			if key == ord("q"):
				break
			elif key == ord("s"):
				# Save manual snapshot
				p = out_dir / f"manual_{int(time.time())}.jpg"
				cv2.imwrite(str(p), frame)
				print(f"Saved {p}")

	except KeyboardInterrupt:
		print("Interrupted by user")
	finally:
		cap.release()
		cv2.destroyAllWindows()


if __name__ == "__main__":
	main()
