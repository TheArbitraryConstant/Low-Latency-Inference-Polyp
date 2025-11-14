import ctypes
import time
import threading
from OpenGL.GLUT import *
from pypylon import pylon
import cv2
import genicam
import signal
import sys
import os

from pathlib import Path
from ultralytics import YOLO
import openvino as ov
import numpy as np
import collections
import argparse

# ==== Argument Parsing ====
parser = argparse.ArgumentParser(description="Camera Trigger + Inference + Display")
parser.add_argument("-CPU", dest="device", action="store_const", const="CPU", help="Use CPU for inference")
parser.add_argument("-GPU", dest="device", action="store_const", const="GPU", help="Use GPU (Intel iGPU) for inference")
parser.add_argument("-NPU", dest="device", action="store_const", const="NPU", help="Use NPU (e.g., Myriad/X) for inference")
parser.add_argument("-graph", dest="graph", action="store_true", help="Show live latency graph (currently inactive)")

args = parser.parse_args()
if args.device is None:
    parser.error("You must specify one of: -CPU, -GPU, or -NPU")

inference_device = args.device
show_latency_graph = args.graph

# 🔧 Adjust this value to control inference frequency (in milliseconds)
inference_delay_ms = 65  # e.g., 100ms = 10 FPS max

# ==== Set Real-Time Scheduling Priority ====
SCHED_FIFO = 1

def set_realtime_priority():
    try:
        pid = 0  # 0 = current thread
        param = os.sched_param(35)  # Priority: 1 (low) to 99 (high)
        os.sched_setscheduler(pid, SCHED_FIFO, param)
        print("🔧 Sync thread priority set to real-time (SCHED_FIFO)")
    except PermissionError:
        print("⚠️ Cannot set real-time priority (requires root or CAP_SYS_NICE)")
    except OSError as e:
        print(f"⚠️ Failed to set real-time priority: {e}")

# ==== OpenGL VBlank Sync ====
libGL = ctypes.cdll.LoadLibrary("libGL.so.1")
glXWaitVideoSyncSGI = libGL.glXWaitVideoSyncSGI
glXWaitVideoSyncSGI.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
glXWaitVideoSyncSGI.restype = ctypes.c_int

def wait_for_vblank():
    counter = ctypes.c_uint()
    if glXWaitVideoSyncSGI(1, 0, ctypes.byref(counter)) != 0:
        raise RuntimeError("glXWaitVideoSyncSGI failed")
    return time.perf_counter()

# ==== Camera Setup ====
camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
camera.Open()
camera.TriggerSelector.SetValue("FrameStart")
camera.TriggerMode.SetValue("On")
camera.TriggerSource.SetValue("Software")
camera.AcquisitionMode.SetValue("Continuous")
camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

converter = pylon.ImageFormatConverter()
converter.OutputPixelFormat = pylon.PixelType_RGB8packed
converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

# ==== Shared State ====
exit_event = threading.Event()
inference_lock = threading.Lock()
frame_lock = threading.Lock()

latest_display_frame = None
latest_inference_frame = None
inference_results = []
inference_fps = 0.0

# ==== Display Thread ====
def display_thread_func():
    global inference_results, inference_fps, latest_display_frame

    while not exit_event.is_set():
        t_start = time.perf_counter()

        with frame_lock:
            if latest_display_frame is None:
                time.sleep(0.001)
                continue
            frame = latest_display_frame.copy()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


        t1 = time.perf_counter()
        annotated_frame = frame.copy()

        with inference_lock:
            detections = list(inference_results)
            fps = inference_fps
        t2 = time.perf_counter()

        for (x1, y1, x2, y2, label) in detections:
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        cv2.putText(annotated_frame, f"Inference: {fps:.1f} FPS", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Camera Frame", annotated_frame)
        if cv2.waitKey(1) == 27:
            exit_event.set()
            break

        t_end = time.perf_counter()
        latency_ms = (t_end - t_start) * 1e3
        print(
            f"⏱️ Display thread time: {latency_ms:.2f} ms "
            f"(frame_copy: {(t1 - t_start) * 1e3:.2f}, "
            f"lock + draw: {(t2 - t1) * 1e3:.2f}, "
            f"render + wait: {(t_end - t2) * 1e3:.2f})"
        )

    cv2.destroyAllWindows()

# ==== Inference Thread ====
def inference_thread_func():
    global det_model, inference_results, inference_fps, latest_inference_frame

    print("🧠 Inference thread running...")
    processing_times = collections.deque()
    last_inference_time = 0

    while not exit_event.is_set():
        now = time.perf_counter()
        elapsed_ms = (now - last_inference_time) * 1000
        if elapsed_ms < inference_delay_ms:
            time.sleep(0.001)
            continue

        with inference_lock:
            if latest_inference_frame is None:
                time.sleep(0.001)
                continue
            frame = latest_inference_frame.copy()

        start_time = time.perf_counter()
        results = det_model.predict(source=frame, verbose=False)
        stop_time = time.perf_counter()
        last_inference_time = stop_time

        duration = (stop_time - start_time) * 1000
        processing_times.append(duration)
        if len(processing_times) > 100:
            processing_times.popleft()

        avg_time = np.mean(processing_times)
        fps = 1000 / avg_time if avg_time > 0 else 0

        detections = []
        r = results[0]
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls)
            conf = box.conf.item()
            label = f"{r.names[cls]} {conf:.2f}"
            detections.append((x1, y1, x2, y2, label))

        with inference_lock:
            inference_results = detections
            inference_fps = fps

        print(f"🧠 Inference: {avg_time:.1f} ms ({fps:.1f} FPS)")

# ==== OpenGL Context ====
context_ready = False

def display():
    global context_ready
    context_ready = True
    print("✅ OpenGL context ready.")

# ==== Main Sync Loop ====
def sync_loop():
    set_realtime_priority()  # 🔧 Apply real-time scheduling

    global latest_display_frame, latest_inference_frame
    frame_count = 0
    prev_trigger_time = None
    max_frames = 50000
    min_interval = 0.010  # 10 ms

    while not context_ready and not exit_event.is_set():
        time.sleep(0.001)

    print("🔄 Starting sync loop...")

    # while frame_count < max_frames and not exit_event.is_set():
    while True:
        while True:
            t_vblank = wait_for_vblank()
            if prev_trigger_time is None or (t_vblank - prev_trigger_time) >= min_interval:
                break

        t_sync_start = time.perf_counter()

        try:
            camera.WaitForFrameTriggerReady(20, pylon.TimeoutHandling_ThrowException)
            camera.TriggerSoftware()
        except genicam.GenericException as e:
            print(f"⚠️ Trigger skipped: {e}")
            continue

        t_trigger = time.perf_counter()

        t_grab_start = time.perf_counter()
        grab = camera.RetrieveResult(500, pylon.TimeoutHandling_ThrowException)
        t_grab_end = time.perf_counter()

        t_convert_start = time.perf_counter()
        if grab.GrabSucceeded():
            img = converter.Convert(grab).GetArray()
        t_convert_end = time.perf_counter()
        grab.Release()

        with frame_lock:
            latest_display_frame = img
        with inference_lock:
            latest_inference_frame = img

        t_sync_end = time.perf_counter()

        print(
            f"#{frame_count}: VBlank @ {t_vblank:.6f}, Trigger @ {t_trigger:.6f}, "
            f"Δ = {(t_trigger - t_vblank) * 1e3:.2f} ms"
        )
        print(
            f"🧪 Trigger→Grab: {(t_grab_start - t_trigger)*1e3:.2f} ms, "
            f"Grab: {(t_grab_end - t_grab_start)*1e3:.2f} ms, "
            f"Convert: {(t_convert_end - t_convert_start)*1e3:.2f} ms, "
            f"SyncLoop Total: {(t_sync_end - t_sync_start)*1e3:.2f} ms"
        )

        if prev_trigger_time is not None:
            interval = (t_trigger - prev_trigger_time) * 1e3
            print(f"Interval: {interval:.2f} ms")
        prev_trigger_time = t_trigger

        frame_count += 1

    exit_event.set()
    camera.StopGrabbing()
    camera.Close()
    print("✅ Camera stopped.")
    sys.exit(0)

# ==== Signal Handling ====
signal.signal(signal.SIGINT, lambda sig, frame: exit_event.set())

# ==== Load YOLOv11 OpenVINO Model ====
print("🧠 Loading model...")
det_model_path = Path("best_openvino_model/best.xml")
core = ov.Core()
det_ov_model = core.read_model(det_model_path)
compiled_model = core.compile_model(det_ov_model, inference_device)
print(f"✅ Model compiled for device: {inference_device}")
det_model = YOLO(det_model_path.parent, task="detect")

if det_model.predictor is None:
    custom = {"conf": 0.25, "batch": 1, "save": False, "mode": "predict"}
    args = {**det_model.overrides, **custom}
    det_model.predictor = det_model._smart_load("predictor")(overrides=args, _callbacks=det_model.callbacks)
    det_model.predictor.setup_model(model=det_model.model)

det_model.predictor.model.ov_compiled_model = compiled_model
print("✅ Model ready.")

# ==== Start Threads ====
threading.Thread(target=display_thread_func, daemon=True).start()
threading.Thread(target=inference_thread_func, daemon=True).start()

# ==== Start OpenGL Main Loop ====
glutInit()
glutInitDisplayMode(GLUT_RGBA | GLUT_SINGLE)
glutInitWindowSize(100, 100)
glutCreateWindow(b"OpenGL Context for VBlank Sync")
glutDisplayFunc(display)
glutIdleFunc(sync_loop)
glutMainLoop()
