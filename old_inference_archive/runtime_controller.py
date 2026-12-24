import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


import torchvision.transforms as transforms
from torchvision import models


from PIL import Image
import time
import os
import csv
import threading
import queue
from flask import Flask, Response, jsonify
from collections import deque
import logging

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


try:
    from gpiozero import Device, DigitalOutputDevice
    from gpiozero.pins.lgpio import LGPIOFactory

    Device.pin_factory = LGPIOFactory()
    GPIO_AVAILABLE = True
except ImportError:
    logger.error("Warning: gpiozero with LGPIO not available, using mock GPIO control")
    GPIO_AVAILABLE = False

    class DigitalOutputDevice:
        def __init__(self, pin):
            self.pin = pin

        def on(self):
            logger.info(f"Mock: GPIO {self.pin} HIGH")

        def off(self):
            logger.info(f"Mock: GPIO {self.pin} LOW")


class LightingClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(LightingClassifier, self).__init__()
        self.resnet = models.resnet18(weights=None)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    # Forward pass to logits.
    def forward(self, x):
        return self.resnet(x)


class RealTimeLightingClassifier:
    def __init__(self, model_path, device="cpu"):
        self.device = torch.device(device)
        self.class_names = {0: "HIGH", 1: "MEDIUM", 2: "LOW"}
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

    # Load the ResNet lighting classifier checkpoint.
    def _load_model(self, model_path):
        model = LightingClassifier(num_classes=3).to(self.device)
        state_dict = torch.load(model_path, map_location=self.device)
        if "resnet.fc.1.weight" in state_dict and "resnet.fc.weight" not in state_dict:
            print("Fixing state dict keys for compatibility...")
            state_dict["resnet.fc.weight"] = state_dict.pop("resnet.fc.1.weight")
            state_dict["resnet.fc.bias"] = state_dict.pop("resnet.fc.1.bias")
            keys_to_remove = [k for k in state_dict.keys() if "resnet.fc.0" in k]
            for key in keys_to_remove:
                del state_dict[key]
        model.load_state_dict(state_dict)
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


class RPi5LEDController:
    def __init__(self, control_pin=17):
        self.control_pin = control_pin
        self.device = DigitalOutputDevice(self.control_pin)

    # Apply GPIO state for off/dim/high beam.
    def set_light_state(self, state):
        if state in ("BRIGHT", "ON", "HIGH"):
            self.device.on()
            logger.info("GPIO 17 HIGH (BRIGHT)")
        else:
            self.device.off()
            logger.info("GPIO 17 LOW (OFF/DIM)")

    # Reset GPIO pins on shutdown.
    def cleanup(self):
        self.device.off()


class LightController:
    def __init__(self):
        self.state = "OFF"
        self.led_controller = RPi5LEDController()

    # Update beam state based on lighting + hazards.
    def update(self, lighting_class, face_detected, car_front_detected):
        old_state = self.state

        if lighting_class == "HIGH":
            self.state = "OFF"
        elif lighting_class == "MEDIUM":
            self.state = "OFF"
        elif lighting_class == "LOW":
            self.state = "DIM" if (face_detected or car_front_detected) else "HIGH"

        if old_state != self.state:
            self.led_controller.set_light_state(self.state)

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


# Decide whether to dim based on recent relevance scores.
def temporal_decision(buffer, score_threshold=0.3, min_hits=3, time_window=3.0):
    """
    Decide whether to dim based on recent relevance scores.

    buffer: deque of (timestamp, score)
    score_threshold: how confident a frame must be
    min_hits: how many such frames are required
    time_window: seconds to look back
    """

    now = time.time()
    hits = 0

    for ts, score in buffer:
        if now - ts <= time_window and score >= score_threshold:
            hits += 1

    return hits >= min_hits


# Stream frames and run inference in the background.
def generate_frames(
    model_path="lighting_classifier_smooth.pth",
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

    relevance_model = torch.jit.load("light_relevance_cnn.pt").to(device)
    relevance_model.eval()

    lighting_classifier = RealTimeLightingClassifier(model_path, device=device)
    _ = lighting_classifier

    light_controller = LightController()

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "timeout;15000000|stimeout;15000000"

    def _make_cap(src):
        if isinstance(src, str):
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(int(src))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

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

    relevance_buffer = deque(maxlen=20)

    def inference_worker():
        while not stop_event.is_set():
            try:
                frame_to_process = inference_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:

                resized = cv2.resize(frame_to_process, (96, 96))
                rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
                tensor = tensor.unsqueeze(0).to(device)

                with torch.no_grad():
                    relevance_score = relevance_model(tensor).item()

                now = time.time()
                relevance_buffer.append((now, relevance_score))

                should_dim = temporal_decision(relevance_buffer)
                last_dim_time = 0
                DIM_HOLD_TIME = 5.0

                if should_dim:
                    last_dim_time = now
                    light_controller.led_controller.set_light_state("DIM")
                elif now - last_dim_time < DIM_HOLD_TIME:
                    light_controller.led_controller.set_light_state("DIM")
                else:
                    light_controller.led_controller.set_light_state("HIGH")

                logger.info(
                    f"[Temporal] score={relevance_score:.2f}, "
                    f"buffer={len(relevance_buffer)}, dim={should_dim}"
                )

            except Exception as e:
                logger.error(f"[Inference] Error: {e}")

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
            global LATEST_FRAME_BYTES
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


# Simple status endpoint for saved image count.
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


# Expose recent log lines to the UI.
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


# CLI entry point for capture + web UI.
def main():
    # Model paths and stream URL (update to match your environment).
    MODEL_PATH = "lighting_classifier_smooth.pth"
    FACE_MODEL = "yolov8n-face.pt"
    CAR_MODEL = "car-front-back.pt"
    DEVICE = "cpu"
    ESP32_CAMERA_URL = "http://10.42.0.38:81/stream"

    capture_thread = threading.Thread(
        target=generate_frames,
        kwargs={
            "model_path": MODEL_PATH,
            "face_model_path": FACE_MODEL,
            "car_model_path": CAR_MODEL,
            "device": DEVICE,
            "camera_id": ESP32_CAMERA_URL,
            "inference_interval": 0.5,
        },
        daemon=False,
    )
    capture_thread.start()
    logger.info("* Capture & processing loop started (runs even without browser)")

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)


if __name__ == "__main__":
    main()
