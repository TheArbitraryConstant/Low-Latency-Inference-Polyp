from pathlib import Path
from ultralytics import YOLO
import openvino as ov
import cv2
import collections
import time
import numpy as np
import sys

# --- Parse device argument ---
device_arg = sys.argv[1].lstrip('-').upper() if len(sys.argv) > 1 else "CPU"
core = ov.Core()
available_devices = core.available_devices
print("Available OpenVINO devices:", available_devices)

if device_arg not in available_devices:
    print(f"[WARNING] '{device_arg}' not found, falling back to CPU.")
    device_arg = "CPU"

print(f"Using OpenVINO device: {device_arg}")

# --- Load and compile OpenVINO model manually ---
model_path = Path("best_openvino_model") / "best.xml"
if not model_path.exists():
    print(f"[ERROR] Model file not found at: {model_path}")
    sys.exit(1)

det_ov_model = core.read_model(model_path)
compiled_model = core.compile_model(det_ov_model, device_arg)
print(f"Compiled OpenVINO model for device: {device_arg}")

# --- Load YOLO model and initialize predictor ---
det_model = YOLO("best_openvino_model", task="detect")

if det_model.predictor is None:
    args = {"conf": 0.25, "batch": 1, "save": False, "mode": "predict"}
    overrides = {**det_model.overrides, **args}
    det_model.predictor = det_model._smart_load("predictor")(overrides=overrides, _callbacks=det_model.callbacks)
    det_model.predictor.setup_model(model=det_model.model)

# ✅ Inject our manually compiled OpenVINO model
print("[INFO] Injecting GPU-compiled OpenVINO model...")
det_model.predictor.model.ov_compiled_model = compiled_model

# --- Input video setup ---
input_video = Path("test_input.avi").resolve()
if not input_video.exists():
    print(f"[ERROR] Input video file not found: {input_video}")
    sys.exit(1)

# --- Inference Loop ---
def run_object_detection(source=0, video_width=None, skip_first_frames=0):
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {source}")
        return

    for _ in range(skip_first_frames):
        cap.read()

    print("Starting inference...")
    title = "Press ESC to Exit"
    cv2.namedWindow(title, cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_AUTOSIZE)
    processing_times = collections.deque()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of video or cannot read frame.")
                break

            if video_width:
                scale = video_width / max(frame.shape)
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            input_image = np.array(frame)
            start_time = time.time()
            detections = det_model(input_image, verbose=False)
            end_time = time.time()

            frame = detections[0].plot()
            processing_times.append(end_time - start_time)
            if len(processing_times) > 200:
                processing_times.popleft()

            fps = 1000 / (np.mean(processing_times) * 1000)
            inference_time = np.mean(processing_times) * 1000
            _, f_width = frame.shape[:2]

            cv2.putText(
                frame,
                f"Inference: {inference_time:.1f}ms ({fps:.1f} FPS)",
                (20, 40),
                cv2.FONT_HERSHEY_COMPLEX,
                f_width / 1000,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(title, frame)
            if cv2.waitKey(1) == 27:  # ESC
                break

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

# --- Run ---
run_object_detection(source=input_video)
