import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from ultralytics import YOLO
from PIL import Image
import time
import os
import csv
import threading
import queue
from flask import Flask, Response, jsonify
from collections import deque
import logging
import platform

LATEST_FRAME_BYTES = None
LATEST_FRAME_LOCK = threading.Lock()
LOG_BUFFER = deque(maxlen=500)
LOG_LOCK = threading.Lock()


# Keep recent log lines in memory for the web UI.
class MemoryLogHandler(logging.Handler):
    def emit(self, record):
        msg = self.format(record)
        with LOG_LOCK:
            LOG_BUFFER.append(msg)


logger = logging.getLogger("app")
logger.setLevel(logging.INFO)

formatter = logging.Formatter(
    fmt="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
)


console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)


memory_handler = MemoryLogHandler()
memory_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(memory_handler)


# Detect whether we're running on a Raspberry Pi.
def is_raspberry_pi():
    if platform.system() != "Linux":
        return False
    try:
        with open("/proc/device-tree/model", "r") as f:
            model = f.read().lower()
        return "raspberry pi" in model
    except Exception:
        pass
    try:
        with open("/etc/os-release", "r") as f:
            os_release = f.read().lower()
        return "raspbian" in os_release or "raspberry pi os" in os_release
    except Exception:
        return False


if is_raspberry_pi():
    try:
        from gpiozero import Device, DigitalOutputDevice
        from gpiozero.pins.lgpio import LGPIOFactory

        Device.pin_factory = LGPIOFactory()
        GPIO_AVAILABLE = True
    except ImportError:
        logger.error(
            "Warning: gpiozero with LGPIO not available, using mock GPIO control"
        )
        GPIO_AVAILABLE = False

        class DigitalOutputDevice:
            def __init__(self, pin):
                self.pin = pin

            def on(self):
                logger.info(f"Mock: GPIO {self.pin} HIGH")

            def off(self):
                logger.info(f"Mock: GPIO {self.pin} LOW")

else:
    logger.info("Non-Raspberry Pi OS detected; GPIO control disabled.")
    GPIO_AVAILABLE = False

    class DigitalOutputDevice:
        def __init__(self, pin):
            self.pin = pin

        def on(self):
            logger.info(f"Mock: GPIO {self.pin} HIGH")

        def off(self):
            logger.info(f"Mock: GPIO {self.pin} LOW")


# GPIO pins for relay control; update via env or edit for your wiring.
BEAM_CONTROL_PIN = int(os.getenv("BEAM_CONTROL_PIN", "17"))
OFF_RELAY_PIN = int(os.getenv("OFF_RELAY_PIN", "27"))


class LightingCNN(nn.Module):
    def __init__(self, num_classes=3, width=48, dropout_rate=0.0):
        super().__init__()

        def block(in_ch, out_ch, stride):
            return nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            block(3, width, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            block(width, width * 2, stride=2),
            block(width * 2, width * 4, stride=2),
            block(width * 4, width * 4, stride=2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(width * 4, num_classes),
        )

    # Forward pass to logits.
    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class RealTimeLightingClassifier:
    def __init__(self, model_path, device="cpu"):
        self.device = torch.device(device)
        self.class_names = {0: "day", 1: "twilight", 2: "night"}
        self.colors = {0: (0, 255, 255), 1: (0, 165, 255), 2: (255, 0, 0)}
        self.model = self._load_model(model_path)
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    # Load the classifier checkpoint and restore architecture.
    def _load_model(self, model_path):
        ckpt = torch.load(model_path, map_location=self.device)
        if isinstance(ckpt, dict) and "model_state" in ckpt:
            num_classes = ckpt.get("num_classes", 3)
            width = ckpt.get("width", 48)
            model = LightingCNN(
                num_classes=num_classes, width=width, dropout_rate=0.0
            ).to(self.device)
            model.load_state_dict(ckpt["model_state"])
        else:
            model = LightingCNN(num_classes=3, width=48, dropout_rate=0.0).to(
                self.device
            )
            model.load_state_dict(ckpt)
        model.eval()
        return model

    # Run a single inference on a BGR frame.
    def predict_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        return {
            "class_id": predicted.item(),
            "class_name": self.class_names[predicted.item()],
            "confidence": confidence.item(),
            "probabilities": probabilities[0].cpu().numpy(),
        }

    # Draw prediction panel with class probabilities.
    def draw_prediction(self, frame, prediction, corner="tr"):
        h, w = frame.shape[:2]
        pad = 8
        panel_w = max(200, int(0.28 * w))
        bar_h = 8
        gap = 14

        f_title = 0.6
        f_text = 0.45
        thick = 1

        lines_h = int(2 * 20)
        bars_h = 3 * bar_h + 2 * (gap - bar_h)
        panel_h = pad + lines_h + bars_h + pad + 6

        if corner == "tl":
            x0, y0 = 10, 10
        elif corner == "tr":
            x0, y0 = w - panel_w - 10, 10
        elif corner == "bl":
            x0, y0 = 10, h - panel_h - 10
        else:
            x0, y0 = w - panel_w - 10, h - panel_h - 10

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        cls_name = prediction["class_name"]
        conf = prediction["confidence"]
        color = self.colors[prediction["class_id"]]

        y = y0 + pad + 16
        cv2.putText(
            frame,
            f"Illumination: {cls_name}",
            (x0 + pad, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            f_title,
            color,
            thick,
        )
        y += 20
        cv2.putText(
            frame,
            f"Conf: {conf:.2%}",
            (x0 + pad, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            f_text,
            (255, 255, 255),
            thick,
        )

        y += 10
        label_w = 60
        bar_w = panel_w - (2 * pad + label_w)
        for i, (cid, cname) in enumerate(self.class_names.items()):
            prob = float(prediction["probabilities"][cid])
            y_bar = y + i * gap
            cv2.rectangle(
                frame,
                (x0 + pad, y_bar),
                (x0 + pad + bar_w, y_bar + bar_h),
                (60, 60, 60),
                -1,
            )
            fill = int(bar_w * prob)
            cv2.rectangle(
                frame,
                (x0 + pad, y_bar),
                (x0 + pad + fill, y_bar + bar_h),
                self.colors[cid],
                -1,
            )
            cv2.putText(
                frame,
                f"{cname}: {prob:.1%}",
                (x0 + pad + bar_w + 8, y_bar + bar_h + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                f_text,
                (220, 220, 220),
                1,
            )

        return frame


class FaceDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path).to("cpu")

    # Detect faces with YOLO and return filtered boxes.
    def detect_faces(self, frame):
        results = self.model(frame, verbose=False)[0]
        faces = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            width = x2 - x1
            height = y2 - y1
            aspect_ratio = height / float(width)
            if 0.9 <= aspect_ratio <= 1.5:
                faces.append(((x1, y1, x2, y2), conf))
        return faces


class CarDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path).to("cpu")

    # Detect cars with YOLO and return boxes/labels.
    def detect_cars(self, frame):
        results = self.model(frame, verbose=False)[0]
        cars = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = self.model.names[cls]
            cars.append(((x1, y1, x2, y2), label, conf))
        return cars


class RPi5LEDController:
    def __init__(self, beam_control_pin=BEAM_CONTROL_PIN, off_relay_pin=OFF_RELAY_PIN):
        self.beam_control_pin = beam_control_pin
        self.off_relay_pin = off_relay_pin
        self.beam_device = DigitalOutputDevice(self.beam_control_pin)
        self.off_relay_device = DigitalOutputDevice(self.off_relay_pin)

    # Apply GPIO state for off/dim/high beam.
    def set_light_state(self, state, bright_scene=False):
        if bright_scene:
            self.off_relay_device.on()
            self.beam_device.off()
            logger.info(f"GPIO {self.off_relay_pin} HIGH (LIGHT OFF RELAY)")
            return

        self.off_relay_device.off()
        if state in ("BRIGHT", "ON", "HIGH"):
            self.beam_device.on()
            logger.info(f"GPIO {self.beam_control_pin} HIGH (HIGH BEAM)")
        else:
            self.beam_device.off()
            logger.info(f"GPIO {self.beam_control_pin} LOW (LOW/DIM)")

    # Reset GPIO pins on shutdown.
    def cleanup(self):
        self.beam_device.off()
        self.off_relay_device.off()


class LightController:
    def __init__(self):
        self.state = "OFF"
        self.bright_scene = False
        self.led_controller = RPi5LEDController()

    # Update beam state based on lighting + hazards.
    def update(self, lighting_class, face_detected, car_front_detected):
        old_state = self.state
        old_bright_scene = self.bright_scene
        self.bright_scene = lighting_class == "day"

        if lighting_class == "day":
            self.state = "OFF"
        elif lighting_class == "twilight":
            self.state = "OFF"
        elif lighting_class == "night":
            self.state = "DIM" if (face_detected or car_front_detected) else "HIGH"

        if old_state != self.state or old_bright_scene != self.bright_scene:
            self.led_controller.set_light_state(
                self.state, bright_scene=self.bright_scene
            )

    # Overlay the current beam state on the frame.
    def draw_status(self, frame):
        h, w = frame.shape[:2]
        label = f"Light: {self.state}"
        color = {"DIM": (0, 165, 255), "HIGH": (0, 255, 255), "OFF": (200, 200, 200)}[
            self.state
        ]

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thick = 2

        (tw, th), baseline = cv2.getTextSize(label, font, scale, thick)
        pad = 6
        x = w - tw - pad - 10
        y = h - pad - 10

        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x - pad, y - th - pad),
            (x + tw + pad, y + baseline + pad),
            (0, 0, 0),
            -1,
        )
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        cv2.putText(frame, label, (x, y), font, scale, color, thick)
        return frame


def generate_frames(
    model_path="models/lighting_cnn_classifier.pth",
    face_model_path="yolov8n-face.pt",
    car_model_path="car-front-back.pt",
    device="cpu",
    camera_id=0,
    inference_interval=1.0,
):
    """
    Creates an MJPEG stream generator. This is the same logic as run_combined(),
    but yields JPEG frames for Flask instead of opening a GUI window.
    """
    global LATEST_FRAME_BYTES
    lighting_classifier = RealTimeLightingClassifier(model_path, device=device)
    face_detector = FaceDetector(face_model_path)
    car_detector = CarDetector(car_model_path)
    light_controller = LightController()

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;15000000|stimeout;15000000"

    # Open a camera/stream source with a small buffer.
    def _make_cap(src):
        if isinstance(src, str):
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(int(src))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    # Retry opening the camera/stream source with a timeout.
    def _open_with_retry(src, timeout_sec=180, retry_interval=5):
        """
        Keep trying to open the camera up to timeout_sec seconds.
        Returns (cap, src) or (None, None) if it fails.
        """
        start = time.time()
        attempt = 0
        while time.time() - start < timeout_sec:
            attempt += 1
            logger.info(f"[Video] Attempt {attempt} to open source: {src}")
            cap = _make_cap(src)
            if cap.isOpened():
                logger.info(f"[Video] Successfully opened source: {src}")
                return cap, src
            cap.release()
            logger.error(
                f"[Video] Failed to open {src}, retrying in {retry_interval}s..."
            )
            time.sleep(retry_interval)

        logger.error(
            f"[Video] Giving up: could not open {src} after {timeout_sec} seconds."
        )
        return None, None

    primary_src = camera_id
    cap, current_src = _open_with_retry(primary_src, timeout_sec=180, retry_interval=5)

    cap, current_src = _open_with_retry(primary_src, timeout_sec=180, retry_interval=5)

    if cap is None:
        logger.error("Error: Could not open any video source.")
        return

    inference_queue = queue.Queue(maxsize=1)
    stop_event = threading.Event()
    preds_lock = threading.Lock()
    shared_preds = {"lighting": None, "faces": [], "cars": []}

    def inference_worker():
        while not stop_event.is_set():
            try:
                frame_to_process = inference_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                lighting_pred = lighting_classifier.predict_frame(frame_to_process)
                faces = face_detector.detect_faces(frame_to_process)
                cars = car_detector.detect_cars(frame_to_process)
                with preds_lock:
                    shared_preds["lighting"] = lighting_pred
                    shared_preds["faces"] = faces
                    shared_preds["cars"] = cars
                face_detected = len(faces) > 0
                car_front_detected = any("front" in label for (_, label, _) in cars)
                light_controller.update(
                    lighting_pred["class_name"], face_detected, car_front_detected
                )
            except Exception as e:
                logger.error("[Inference] Error:", e)
            finally:
                inference_queue.task_done()

    worker_thread = threading.Thread(target=inference_worker, daemon=True)
    worker_thread.start()

    consecutive_fail = 0
    last_ok_time = time.time()
    last_request_time = 0.0

    try:
        data_dir = "button_data"
        os.makedirs(data_dir, exist_ok=True)
        csv_path = os.path.join(data_dir, "button_log.csv")

        last_time = time.time()

        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                consecutive_fail += 1
                if consecutive_fail >= 10 or (time.time() - last_ok_time) > 1.0:
                    logger.error(
                        "[Video] Read failure/stall detected. Reconnecting with timeout..."
                    )
                    cap.release()

                    cap, current_src = _open_with_retry(
                        primary_src, timeout_sec=180, retry_interval=5
                    )

                    cap, current_src = _open_with_retry(
                        primary_src, timeout_sec=180, retry_interval=5
                    )
                    if cap is None:
                        logger.error(
                            "Error: Reconnect failed after timeout. Exiting capture loop."
                        )
                        break

                    consecutive_fail = 0
                    last_ok_time = time.time()

                time.sleep(0.05)
                continue

            consecutive_fail = 0
            last_ok_time = time.time()

            now = time.time()
            if (now - last_request_time) >= inference_interval:
                try:
                    inference_queue.put_nowait(frame.copy())
                    last_request_time = now
                except queue.Full:
                    pass

            with preds_lock:
                lighting_pred = shared_preds["lighting"]
                faces = list(shared_preds["faces"]) if shared_preds["faces"] else []
                cars = list(shared_preds["cars"]) if shared_preds["cars"] else []

            annotated = frame.copy()

            now_time = time.time()
            if now_time - last_time >= 5:
                timestamp = int(time.time() * 1000)
                img_filename = f"frame_{timestamp}.jpg"
                img_path = os.path.join(data_dir, img_filename)

                try:
                    cv2.imwrite(img_path, annotated)
                except Exception as _e:
                    logger.error(
                        "Warning: failed to write annotated image, saving raw frame:",
                        _e,
                    )
                    cv2.imwrite(img_path, frame)
                last_time = now_time

                button_pressed = False

                csv_path = os.path.join(data_dir, "button_log.csv")

                lighting_conf = lighting_pred["confidence"] if lighting_pred else ""
                human_detected = len(faces) > 0
                car_detected = len(cars) > 0
                with open(csv_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [
                            timestamp,
                            button_pressed,
                            light_controller.state,
                            lighting_conf,
                            human_detected,
                            car_detected,
                        ]
                    )

            ret2, buffer = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            )
            if not ret2:
                continue
            frame_bytes = buffer.tobytes()
            with LATEST_FRAME_LOCK:
                LATEST_FRAME_BYTES = frame_bytes

    finally:

        stop_event.set()
        try:
            worker_thread.join(timeout=1.0)
        except Exception:
            pass

        light_controller.led_controller.set_light_state("OFF")
        light_controller.led_controller.cleanup()
        try:
            cap.release()
        except Exception:
            pass


app = Flask(__name__)


# Yield the latest frame from memory as MJPEG.
def mjpeg_generator():
    while True:
        with LATEST_FRAME_LOCK:
            frame_bytes = LATEST_FRAME_BYTES

        if frame_bytes is None:

            time.sleep(0.1)
            continue

        yield (
            b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


# MJPEG streaming endpoint.
@app.route("/video")
def video():
    return Response(
        mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# Single latest-frame endpoint.
@app.route("/frame")
def frame():
    with LATEST_FRAME_LOCK:
        frame_bytes = LATEST_FRAME_BYTES

    if frame_bytes is None:
        return "No frame yet", 503
    return Response(frame_bytes, mimetype="image/jpeg")


# Simple status endpoint for the web UI.
@app.route("/status")
def status():
    data_dir = "button_data"
    try:

        count = sum(1 for name in os.listdir(data_dir) if name.lower().endswith(".jpg"))
    except FileNotFoundError:
        count = 0
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    return jsonify({"ok": True, "image_count": count})


# Expose recent log lines to the web UI.
@app.route("/logs")
def logs():
    with LOG_LOCK:
        return jsonify({"lines": list(LOG_BUFFER)})


# Web UI for status/logs/last frame.
@app.route("/")
def index():
    return """
    <!doctype html>
    <html lang="en">
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
        <title>Smart Bike Light - Status</title>
        <style>
          :root{
            --bg1:#0b1020;
            --bg2:#0f1a33;
            --card:#121a2f;
            --card2:#0f162a;
            --text:#e9eefc;
            --muted:#a9b4d6;
            --border:rgba(255,255,255,.10);

            --cyan:#26e6ff;
            --purple:#a78bfa;
            --green:#34d399;
            --yellow:#fbbf24;
            --red:#fb7185;
          }
          *{box-sizing:border-box}
          body{
            margin:0;
            font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, "Apple Color Emoji","Segoe UI Emoji";
            color:var(--text);
            background: radial-gradient(1200px 700px at 20% -10%, rgba(38,230,255,.20), transparent 60%),
                        radial-gradient(1000px 600px at 110% 10%, rgba(167,139,250,.18), transparent 55%),
                        linear-gradient(180deg, var(--bg1), var(--bg2));
            min-height:100vh;
            padding: 16px 14px 22px;
          }
          .wrap{
            max-width: 520px;
            margin: 0 auto;
          }
          .header{
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:12px;
            padding: 6px 2px 12px;
          }
          .title{
            display:flex;
            flex-direction:column;
            gap:4px;
          }
          h1{
            font-size: 20px;
            line-height: 1.2;
            margin:0;
            letter-spacing:.2px;
          }
          .subtitle{
            font-size: 13px;
            color: var(--muted);
          }
          .pill{
            padding: 8px 10px;
            border: 1px solid var(--border);
            border-radius: 999px;
            background: rgba(255,255,255,.06);
            font-size: 12px;
            color: var(--muted);
            white-space:nowrap;
          }

          .grid{
            display:grid;
            grid-template-columns: 1fr;
            gap: 12px;
          }

          .card{
            border: 1px solid var(--border);
            border-radius: 16px;
            background: rgba(18,26,47,.78);
            box-shadow: 0 12px 28px rgba(0,0,0,.25);
            overflow:hidden;
          }
          .cardHead{
            padding: 14px 14px 10px;
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:12px;
            background: linear-gradient(180deg, rgba(255,255,255,.06), transparent);
          }
          .cardTitle{
            font-size: 14px;
            margin:0;
            color: var(--text);
            display:flex;
            align-items:center;
            gap:8px;
            letter-spacing:.2px;
          }
          .badge{
            font-size:12px;
            padding: 5px 10px;
            border-radius: 999px;
            border: 1px solid var(--border);
            background: rgba(255,255,255,.06);
            color: var(--muted);
          }
          .cardBody{
            padding: 12px 14px 14px;
          }

          .bigNumber{
            font-size: 44px;
            font-weight: 800;
            letter-spacing: .5px;
            margin: 2px 0 6px;
          }
          .hint{
            font-size: 13px;
            color: var(--muted);
          }

          .row{
            display:flex;
            gap:10px;
            align-items:center;
            justify-content:space-between;
            margin-top:10px;
          }
          .dot{
            width:10px;height:10px;border-radius:999px; display:inline-block;
            box-shadow: 0 0 0 4px rgba(255,255,255,.05);
          }
          .ok{ background: var(--green); }
          .warn{ background: var(--yellow); }
          .bad{ background: var(--red); }

          .btnRow{
            display:flex;
            gap:10px;
            margin-top:12px;
          }
          button{
            flex:1;
            border: 1px solid var(--border);
            background: rgba(255,255,255,.06);
            color: var(--text);
            padding: 11px 12px;
            border-radius: 12px;
            font-size: 14px;
            font-weight: 600;
          }
          button:active{ transform: translateY(1px); }

          .logs{
            background: rgba(0,0,0,.35);
            border: 1px solid rgba(255,255,255,.10);
            border-radius: 14px;
            padding: 10px;
            height: 340px;
            overflow-y:auto;
            white-space: pre-wrap;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
            font-size: 12px;
            line-height: 1.35;
          }
          .logLine{ color:
          .logInfo{ color:
          .logWarn{ color:
          .logErr{ color:

          .footer{
            margin-top: 12px;
            text-align:center;
            color: var(--muted);
            font-size: 12px;
          }
          code{ color: var(--cyan); }

          @media (min-width: 480px){
            h1{ font-size:22px; }
            .bigNumber{ font-size:52px; }
          }
        </style>
      </head>

      <body>
        <div class="wrap">
          <div class="header">
            <div class="title">
              <h1>Smart Bike Light</h1>
              <div class="subtitle">Live status for <code>button_data/</code> and runtime logs</div>
            </div>
            <div class="pill" id="pill">Updating…</div>
          </div>

          <div class="grid">

            <div class="card">
              <div class="cardHead">
                <div class="cardTitle">
                  <span class="dot ok" id="statusDot"></span>
                  Image Capture
                </div>
                <div class="badge" id="lastUpdated">—</div>
              </div>
              <div class="cardBody">
                <div class="bigNumber" id="count">—</div>
                <div class="hint">Total images currently saved.</div>

                <div class="btnRow">
                  <button onclick="refreshAll()">Refresh now</button>
                  <button onclick="toggleAuto()" id="autoBtn">Auto: ON</button>
                </div>
              </div>
            </div>

            <div class="card">
              <div class="cardHead">
                <div class="cardTitle">
                  <span style="display:inline-block;width:10px;height:10px;border-radius:999px;background:var(--purple);box-shadow:0 0 0 4px rgba(167,139,250,.12)"></span>
                  Logs
                </div>
                <div class="badge">last 500 lines</div>
              </div>
              <div class="cardBody">
                <div class="logs" id="logs">Loading logs…</div>
              </div>
            </div>

            <div class="card">
                <div class="cardHead">
                    <div class="cardTitle">
                    <span style="display:inline-block;width:10px;height:10px;border-radius:999px;background:var(--cyan);box-shadow:0 0 0 4px rgba(38,230,255,.12)"></span>
                    Last Frame
                    </div>
                    <div class="badge">refresh: 5s</div>
                </div>
                <div class="cardBody">
                    <div style="border:1px solid rgba(255,255,255,.10); border-radius:14px; overflow:hidden; background: rgba(0,0,0,.25);">
                    <img id="lastFrame" src="/frame" alt="Last frame"
                        style="width:100%; height:auto; display:block;" />
                    </div>
                    <div class="hint" style="margin-top:10px;">
                    Preview from Pi memory buffer (not directly from ESP32).
                    </div>
                </div>
                </div>


          </div>

          <div class="footer">
            Refresh interval: <code>5s</code>. Use the Pi hotspot IP: <code>10.42.0.1</code>.
          </div>
        </div>

        <script>
          let auto = true;
          let timer = null;

          function setDot(state){
            const dot = document.getElementById('statusDot');
            dot.classList.remove('ok','warn','bad');
            dot.classList.add(state);
          }
          function refreshFrame(){
            const img = document.getElementById('lastFrame');
            if(!img) return;
            img.src = '/frame?ts=' + Date.now(); // cache-bust
            }


          async function refreshStatus(){
            try{
              const r = await fetch('/status', { cache: 'no-store' });
              const j = await r.json();
              if(!j.ok) throw new Error(j.error || 'status error');

              document.getElementById('count').textContent = j.image_count;
              const t = new Date();
              document.getElementById('lastUpdated').textContent = t.toLocaleTimeString();
              document.getElementById('pill').textContent = 'Updated ' + t.toLocaleTimeString();

              // Simple health heuristic:
              // if count is a number, we are "ok"
              setDot('ok');
            }catch(e){
              document.getElementById('pill').textContent = 'Status error';
              setDot('bad');
            }
          }

          function formatLogs(lines){
            // Very lightweight coloring by keyword
            return lines.map(line=>{
              const esc = line
                .replaceAll('&','&amp;')
                .replaceAll('<','&lt;')
                .replaceAll('>','&gt;');

              let cls = "logLine logInfo";
              if (esc.includes("ERROR") || esc.includes("Error") || esc.includes("Aborted")) cls = "logLine logErr";
              else if (esc.includes("WARN") || esc.includes("Warning")) cls = "logLine logWarn";

              return `<div class="${cls}">${esc}</div>`;
            }).join("");
          }

          async function refreshLogs(){
            try{
              const r = await fetch('/logs', { cache: 'no-store' });
              const j = await r.json();
              const el = document.getElementById('logs');
              el.innerHTML = formatLogs(j.lines || []);
              el.scrollTop = el.scrollHeight;
            }catch(e){
              document.getElementById('logs').textContent = 'Error loading logs';
            }
          }

          async function refreshAll(){
            await refreshStatus();
            await refreshLogs();
            refreshFrame();
          }

          function startAuto(){
            if(timer) clearInterval(timer);
            timer = setInterval(refreshAll, 5000);
          }

          function stopAuto(){
            if(timer) clearInterval(timer);
            timer = null;
          }

          function toggleAuto(){
            auto = !auto;
            document.getElementById('autoBtn').textContent = 'Auto: ' + (auto ? 'ON' : 'OFF');
            if(auto) startAuto();
            else stopAuto();
          }

          // init
          refreshAll();
          startAuto();
        </script>
      </body>
    </html>
    """


# CLI entry point for combined inference + web UI.
def main():
    MODEL_PATH = "models/lighting_cnn_classifier.pth"
    FACE_MODEL = "yolov8n-face.pt"
    CAR_MODEL = "car-front-back.pt"
    DEVICE = "cpu"
    # ESP32 camera stream URL (update to match your device IP).
    ESP32_CAMERA_URL = "http://10.42.0.38:81/stream"
    camera_source = ESP32_CAMERA_URL if is_raspberry_pi() else 0

    capture_thread = threading.Thread(
        target=generate_frames,
        kwargs={
            "model_path": MODEL_PATH,
            "face_model_path": FACE_MODEL,
            "car_model_path": CAR_MODEL,
            "device": DEVICE,
            "camera_id": camera_source,
            "inference_interval": 0.5,
        },
        daemon=False,
    )
    capture_thread.start()
    logger.info("* Capture & processing loop started (runs even without browser)")

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)


if __name__ == "__main__":
    main()
