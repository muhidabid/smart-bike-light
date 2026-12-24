import logging
import threading
import time
from typing import Dict, Optional, Tuple

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

# GPIO pins for relay control; update to match your wiring.
PIN1_OFF_RELAY = 27
PIN2_BEAM = 17
PIN_ACTIVE_HIGH = True

# Model checkpoint path.
MODEL_PATH = "models/lighting_cnn_multi.pth"
# Camera source index or URL.
CAMERA_SOURCE = 0
INFERENCE_INTERVAL_S = 0.5
SERVER_ENABLED = True
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000
SERVER_STREAM_PATH = "/stream"
SERVER_STATUS_PATH = "/status"
STREAM_FPS = 10


ENV_CLASS_NAMES = {0: "off", 1: "low", 2: "high"}
HAZARD_CLASS_NAMES = {0: "no_hazard", 1: "hazard"}


logger = logging.getLogger("live_multi")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)


try:
    from gpiozero import DigitalOutputDevice

    GPIO_AVAILABLE = True
except Exception:
    GPIO_AVAILABLE = False

    class DigitalOutputDevice:
        def __init__(self, pin, active_high=True):
            self.pin = pin
            self.active_high = active_high

        def on(self):
            logger.info("Mock GPIO %s HIGH", self.pin)

        def off(self):
            logger.info("Mock GPIO %s LOW", self.pin)


if not GPIO_AVAILABLE:
    logger.warning("gpiozero not available; using mock GPIO controller")


class LightingCNNMulti(nn.Module):
    """Shared CNN backbone with two heads."""

    def __init__(
        self, num_env_classes=3, num_hazard_classes=2, width=48, dropout_rate=0.0
    ):
        super().__init__()

        def conv_block(in_ch, out_ch, stride):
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
            conv_block(3, width, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_block(width, width * 2, stride=2),
            conv_block(width * 2, width * 4, stride=2),
            conv_block(width * 4, width * 4, stride=2),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier_env = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(width * 4, num_env_classes),
        )
        self.classifier_hazard = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(width * 4, num_hazard_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier_env(x), self.classifier_hazard(x)


# Load the multi-head CNN model checkpoint.
def _load_model(model_path: str, device: torch.device) -> LightingCNNMulti:
    ckpt = torch.load(model_path, map_location=device)
    if ckpt.get("arch") != "LightingCNNMulti":
        raise ValueError("Checkpoint architecture mismatch.")
    model = LightingCNNMulti(
        width=ckpt["width"],
        num_env_classes=ckpt["num_env_classes"],
        num_hazard_classes=ckpt["num_hazard_classes"],
        dropout_rate=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# Decision logic for beam state from env/hazard predictions.
def _decide_beam(env_pred: int, hazard_pred: int) -> str:
    if env_pred == 0:
        return "off"
    if env_pred == 1:
        return "low"
    return "low" if hazard_pred == 1 else "high"


# Run inference on a single frame.
def _predict_frame(
    model: LightingCNNMulti,
    frame_bgr,
    transform,
    device: torch.device,
) -> Tuple[int, int]:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    image_tensor = transform(pil_image).unsqueeze(0).to(device)
    with torch.no_grad():
        out_env, out_haz = model(image_tensor)
        env_probs = F.softmax(out_env, dim=1)[0].cpu().numpy()
        haz_probs = F.softmax(out_haz, dim=1)[0].cpu().numpy()
    env_pred = int(env_probs.argmax())
    haz_pred = int(haz_probs.argmax())
    return env_pred, haz_pred


# Draw a one-line overlay with current predictions.
def _annotate_frame(
    frame_bgr, env_pred: Optional[int], hazard_pred: Optional[int], decision: str
):
    annotated = frame_bgr.copy()
    env_label = ENV_CLASS_NAMES.get(env_pred, "n/a") if env_pred is not None else "n/a"
    haz_label = (
        HAZARD_CLASS_NAMES.get(hazard_pred, "n/a") if hazard_pred is not None else "n/a"
    )
    text = f"Env: {env_label}  Hazard: {haz_label}  Beam: {decision}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    cv2.rectangle(
        annotated,
        (10, 10),
        (10 + text_w + pad * 2, 10 + text_h + pad * 2),
        (0, 0, 0),
        thickness=-1,
    )
    cv2.putText(
        annotated,
        text,
        (10 + pad, 10 + text_h + pad),
        font,
        scale,
        (0, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return annotated


class FrameStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._meta: Dict[str, Optional[object]] = {
            "env_pred": None,
            "hazard_pred": None,
            "decision": None,
            "updated_at": None,
        }

    # Store the latest annotated frame and metadata.
    def update(self, frame_bgr, env_pred: int, hazard_pred: int, decision: str):
        annotated = _annotate_frame(frame_bgr, env_pred, hazard_pred, decision)
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return
        with self._lock:
            self._jpeg = buf.tobytes()
            self._meta = {
                "env_pred": env_pred,
                "hazard_pred": hazard_pred,
                "decision": decision,
                "updated_at": time.time(),
            }

    # Return the latest JPEG bytes.
    def get_frame(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    # Return the latest prediction metadata.
    def get_meta(self) -> Dict[str, Optional[object]]:
        with self._lock:
            return dict(self._meta)


# Start a small FastAPI server for status + MJPEG streaming.
def _start_server(frame_store: FrameStore):
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse, StreamingResponse
        import uvicorn
    except Exception as exc:
        logger.warning("FastAPI/uvicorn not available; server disabled. (%s)", exc)
        return None

    app = FastAPI()

    @app.get(SERVER_STATUS_PATH)
    def status():
        return JSONResponse(frame_store.get_meta())

    @app.get(SERVER_STREAM_PATH)
    def stream():
        def gen():
            while True:
                frame = frame_store.get_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue
                yield (
                    b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
                time.sleep(1.0 / max(STREAM_FPS, 1))

        return StreamingResponse(
            gen(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    def run():
        uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, log_level="info")

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    logger.info(
        "Server running at http://%s:%s%s", SERVER_HOST, SERVER_PORT, SERVER_STREAM_PATH
    )
    return thread


class GPIOController:
    def __init__(self):
        self.off_relay = DigitalOutputDevice(
            PIN1_OFF_RELAY, active_high=PIN_ACTIVE_HIGH
        )
        self.beam = DigitalOutputDevice(PIN2_BEAM, active_high=PIN_ACTIVE_HIGH)
        self.last_state = None

    # Apply GPIO state based on predictions.
    def apply(self, env_pred: int, hazard_pred: int):

        if env_pred == 0:
            self.off_relay.on()
        else:
            self.off_relay.off()

        if env_pred == 2 and hazard_pred == 0:
            self.beam.on()
        else:
            self.beam.off()

        decision = _decide_beam(env_pred, hazard_pred)
        state = (env_pred, hazard_pred, decision)
        if state != self.last_state:
            logger.info(
                "Env=%s | Hazard=%s | Beam=%s | GPIO1=%s GPIO2=%s",
                ENV_CLASS_NAMES.get(env_pred, str(env_pred)),
                HAZARD_CLASS_NAMES.get(hazard_pred, str(hazard_pred)),
                decision,
                "HIGH" if env_pred == 0 else "LOW",
                "HIGH" if (env_pred == 2 and hazard_pred == 0) else "LOW",
            )
            self.last_state = state

    # Reset GPIO to a safe default state.
    def cleanup(self):
        self.off_relay.on()
        self.beam.off()


# Open a camera source (index or URL).
def _open_capture(source):
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    return cap


# CLI entry point for live inference with GPIO control.
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(MODEL_PATH, device)
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    controller = GPIOController()
    frame_store = FrameStore() if SERVER_ENABLED else None
    if frame_store is not None:
        _start_server(frame_store)
    cap = _open_capture(CAMERA_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera source: {CAMERA_SOURCE}")

    last_infer = 0.0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue

            now = time.time()
            if now - last_infer < INFERENCE_INTERVAL_S:
                continue

            env_pred, hazard_pred = _predict_frame(model, frame, transform, device)
            controller.apply(env_pred, hazard_pred)
            if frame_store is not None:
                decision = _decide_beam(env_pred, hazard_pred)
                frame_store.update(frame, env_pred, hazard_pred, decision)
            last_infer = now
    finally:
        controller.cleanup()
        cap.release()


if __name__ == "__main__":
    main()
