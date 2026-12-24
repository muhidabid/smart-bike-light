import argparse
import atexit
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

try:
    from gpiozero import DigitalOutputDevice
except Exception:
    DigitalOutputDevice = None


BEAM_CLASS_NAMES = {0: "off", 1: "dim", 2: "high"}
IDX2NAME = [BEAM_CLASS_NAMES[i] for i in [0, 1, 2]]


# GroupNorm helper that picks a valid group count for the channel size.
def gn(num_channels: int, num_groups: int = 8):
    g = min(num_groups, num_channels)
    while num_channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, num_channels)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        r = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels, r, kernel_size=1)
        self.fc2 = nn.Conv2d(r, channels, kernel_size=1)

    # Squeeze-and-Excitation forward pass.
    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    # Stochastic depth during training.
    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rnd = x.new_empty(shape).bernoulli_(keep_prob)
        return x * rnd / keep_prob


class ResidualConvBlockGN(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        use_se: bool = False,
        drop_path_p: float = 0.0,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.gn1 = gn(out_ch)
        self.conv2 = nn.Conv2d(
            out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.gn2 = gn(out_ch)
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.drop_path = DropPath(drop_path_p)

        self.proj = None
        if stride != 1 or in_ch != out_ch:
            self.proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                gn(out_ch),
            )

    # Residual block forward pass.
    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.gn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.gn2(out)
        out = self.se(out)

        out = self.drop_path(out)

        if self.proj is not None:
            identity = self.proj(identity)

        out = out + identity
        out = F.relu(out, inplace=True)
        return out


class LightingResidualCNNGN(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        base_width: int = 48,
        blocks=(2, 2, 2, 2),
        dropout_rate: float = 0.25,
        use_se: bool = True,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        C = base_width

        self.stem = nn.Sequential(
            nn.Conv2d(3, C, kernel_size=7, stride=2, padding=3, bias=False),
            gn(C),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        total_blocks = sum(blocks)
        dp = (
            np.linspace(0.0, float(drop_path_rate), total_blocks).tolist()
            if total_blocks > 0
            else []
        )
        self._dp_iter = iter(dp)

        self.stage1 = self._make_stage(C, C, blocks[0], stride=1, use_se=use_se)
        self.stage2 = self._make_stage(C, 2 * C, blocks[1], stride=2, use_se=use_se)
        self.stage3 = self._make_stage(2 * C, 4 * C, blocks[2], stride=2, use_se=use_se)
        self.stage4 = self._make_stage(4 * C, 8 * C, blocks[3], stride=2, use_se=use_se)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(8 * C, num_classes),
        )

    # Consume the next drop-path rate for the current block.
    def _next_dp(self) -> float:
        try:
            return float(next(self._dp_iter))
        except StopIteration:
            return 0.0

    # Build a stage with N residual blocks.
    def _make_stage(
        self, in_ch: int, out_ch: int, n_blocks: int, stride: int, use_se: bool
    ):
        layers = []
        if n_blocks <= 0:
            return nn.Sequential()
        layers.append(
            ResidualConvBlockGN(
                in_ch, out_ch, stride=stride, use_se=use_se, drop_path_p=self._next_dp()
            )
        )
        for _ in range(1, n_blocks):
            layers.append(
                ResidualConvBlockGN(
                    out_ch, out_ch, stride=1, use_se=use_se, drop_path_p=self._next_dp()
                )
            )
        return nn.Sequential(*layers)

    # CNN forward pass to logits.
    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


class GPIOController:
    def __init__(
        self, pin_off_on: int = 24, pin_low_high: int = 25, enabled: bool = True
    ):
        self.enabled = enabled and DigitalOutputDevice is not None
        self.pin_off_on = pin_off_on
        self.pin_low_high = pin_low_high
        self.off_on: Optional[DigitalOutputDevice] = None
        self.low_high: Optional[DigitalOutputDevice] = None

        if self.enabled:
            self.off_on = DigitalOutputDevice(self.pin_off_on, active_high=False)
            self.low_high = DigitalOutputDevice(self.pin_low_high, active_high=True)
        elif enabled and DigitalOutputDevice is None:
            print("[GPIO] gpiozero not available; GPIO control disabled.")

        atexit.register(self.cleanup)

    # Apply GPIO pins for the predicted light class.
    def apply_class(self, cls_idx: int):
        if not self.enabled:
            return

        if cls_idx == 0:
            self.off_on.on()
            self.low_high.off()
        elif cls_idx == 1:
            self.off_on.off()
            self.low_high.off()
        else:
            self.off_on.off()
            self.low_high.on()

    # Reset GPIO pins on exit.
    def cleanup(self):
        if not self.enabled:
            return
        try:
            self.off_on.off()
            self.low_high.off()
        except Exception:
            pass


class LiveInference:
    def __init__(
        self,
        stream_url: str,
        model_path: str,
        device: torch.device,
        infer_interval: float,
        low_to_high_delay: float = 2.0,
        gpio_enabled: bool = True,
        pin_off_on: int = 24,
        pin_low_high: int = 25,
    ):
        self.stream_url = stream_url
        self.model_path = model_path
        self.device = device
        self.infer_interval = infer_interval
        self.low_to_high_delay = max(0.0, float(low_to_high_delay))

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

        self.gpio = GPIOController(pin_off_on, pin_low_high, enabled=gpio_enabled)

        self.cap = self._open_stream()
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

        self.last_pred: Optional[int] = None
        self.last_conf: Optional[float] = None
        self.last_probs: Optional[np.ndarray] = None
        self.last_frame: Optional[np.ndarray] = None
        self.last_annotated: Optional[np.ndarray] = None
        self.last_infer_time = 0.0
        self.last_applied: Optional[int] = None
        self.last_delay_active = False
        self.last_low_seen: Optional[float] = None

    # Load model checkpoint and restore architecture metadata.
    def _load_model(self) -> nn.Module:
        ckpt = torch.load(self.model_path, map_location="cpu")
        base_width = int(ckpt.get("base_width", 48))
        blocks = tuple(ckpt.get("blocks", (2, 2, 2, 2)))
        use_se = bool(ckpt.get("use_se", True))
        dropout_rate = float(ckpt.get("dropout_rate", 0.25))
        drop_path_rate = float(ckpt.get("drop_path_rate", 0.0))

        model = LightingResidualCNNGN(
            num_classes=3,
            base_width=base_width,
            blocks=blocks,
            dropout_rate=dropout_rate,
            use_se=use_se,
            drop_path_rate=drop_path_rate,
        )
        model.load_state_dict(ckpt["model_state"], strict=True)
        return model

    # Open the ESP32 camera stream.
    def _open_stream(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(self.stream_url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open stream: {self.stream_url}")
        return cap

    # Start background inference thread.
    def start(self):
        self.thread.start()

    # Stop inference thread and release resources.
    def stop(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()
        self.gpio.cleanup()

    # Main loop: read frames, run inference, update GPIO, and cache UI output.
    def _loop(self):
        while not self.stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.2)
                try:
                    self.cap.release()
                except Exception:
                    pass
                try:
                    self.cap = self._open_stream()
                except Exception:
                    time.sleep(0.5)
                continue

            now = time.time()
            do_infer = (now - self.last_infer_time) >= self.infer_interval
            if do_infer:
                pred, conf, probs = self._infer(frame)
                applied_pred, delay_active = self._apply_transition_delay(pred, now)
                self.gpio.apply_class(applied_pred)
                annotated = self._annotate(
                    frame, pred, conf, probs, applied_pred, delay_active
                )
                with self.lock:
                    self.last_pred = pred
                    self.last_conf = conf
                    self.last_probs = probs
                    self.last_annotated = annotated
                    self.last_frame = frame
                    self.last_applied = applied_pred
                    self.last_delay_active = delay_active
                self.last_infer_time = now
            else:
                with self.lock:
                    if self.last_pred is not None:
                        annotated = self._annotate(
                            frame,
                            self.last_pred,
                            self.last_conf,
                            self.last_probs,
                            self.last_applied,
                            self.last_delay_active,
                        )
                        self.last_annotated = annotated
                    else:
                        self.last_annotated = frame
                    self.last_frame = frame

    # Run a single forward pass and return class + confidence.
    @torch.no_grad()
    def _infer(self, frame_bgr: np.ndarray) -> Tuple[int, float, np.ndarray]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        tens = self.transform(img).unsqueeze(0).to(self.device, non_blocking=True)
        logits = self.model(tens)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
        pred = int(np.argmax(probs))
        conf = float(np.max(probs))
        return pred, conf, probs

    # Draw prediction + GPIO status overlay on a frame.
    def _annotate(
        self,
        frame_bgr: np.ndarray,
        pred: int,
        conf: Optional[float],
        probs: Optional[np.ndarray],
        applied_pred: Optional[int] = None,
        delay_active: bool = False,
    ):
        annotated = frame_bgr.copy()
        label = IDX2NAME[int(pred)]
        conf_txt = f"{conf:.2f}" if conf is not None else "n/a"
        line1 = f"pred: {label}  conf: {conf_txt}"
        line2 = ""
        if probs is not None:
            line2 = " | ".join(
                [f"{IDX2NAME[i]}={probs[i]:.2f}" for i in range(len(probs))]
            )
        applied_label = (
            IDX2NAME[int(applied_pred)] if applied_pred is not None else "n/a"
        )
        applied_line = f"applied: {applied_label}"
        if delay_active:
            applied_line += f" (hold {self.low_to_high_delay:.0f}s low->high)"

        effective_pred = applied_pred if applied_pred is not None else pred
        if effective_pred == 0:
            gpio_state = "GPIO24=HIGH (off), GPIO25=LOW (low)"
        elif effective_pred == 1:
            gpio_state = "GPIO24=LOW (on), GPIO25=LOW (low)"
        else:
            gpio_state = "GPIO24=LOW (on), GPIO25=HIGH (high)"

        lines = [line1]
        if line2:
            lines.append(line2)
        if applied_pred is not None:
            lines.append(applied_line)
        lines.append(gpio_state)

        for idx, text in enumerate(lines):
            font_scale = 0.8 if idx == 0 else 0.6
            self._draw_label(
                annotated, text, (10, 30 + idx * 30), font_scale=font_scale
            )
        return annotated

    # Draw a single label string with a background box.
    @staticmethod
    def _draw_label(
        img: np.ndarray, text: str, org: Tuple[int, int], font_scale: float = 0.8
    ):
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 2
        color = (255, 255, 255)
        bg_color = (0, 0, 0)
        (w, h), _ = cv2.getTextSize(text, font, font_scale, thickness)
        x, y = org
        cv2.rectangle(img, (x - 6, y - h - 6), (x + w + 6, y + 6), bg_color, -1)
        cv2.putText(img, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

    # Return the latest annotated frame encoded as JPEG.
    def get_annotated_jpeg(self) -> Optional[bytes]:
        with self.lock:
            frame = self.last_annotated
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        return buf.tobytes()

    # Return latest prediction and GPIO status for the API.
    def get_status(self) -> dict:
        with self.lock:
            pred = self.last_pred
            conf = self.last_conf
            probs = self.last_probs.copy() if self.last_probs is not None else None
            applied = self.last_applied
            delay_active = self.last_delay_active
        return {
            "prediction": IDX2NAME[pred] if pred is not None else None,
            "confidence": conf,
            "probs": (
                {IDX2NAME[i]: float(probs[i]) for i in range(len(probs))}
                if probs is not None
                else None
            ),
            "applied": IDX2NAME[applied] if applied is not None else None,
            "delay_active": delay_active,
            "low_to_high_delay": self.low_to_high_delay,
            "gpio": {
                "pin_off_on": self.gpio.pin_off_on,
                "pin_low_high": self.gpio.pin_low_high,
                "enabled": self.gpio.enabled,
            },
        }

    # Optionally hold low-beam before allowing low->high transitions.
    def _apply_transition_delay(self, pred: int, now: float) -> Tuple[int, bool]:
        if pred == 1:
            self.last_low_seen = now
            return pred, False

        if pred == 2 and self.last_applied == 1 and self.low_to_high_delay > 0:
            if (
                self.last_low_seen is not None
                and (now - self.last_low_seen) < self.low_to_high_delay
            ):
                return 1, True

        return pred, False


# Build the FastAPI app that serves video and status endpoints.
def build_app(live: LiveInference) -> FastAPI:
    app = FastAPI()

    # Ensure GPIO and camera are released on shutdown.
    @app.on_event("shutdown")
    def _shutdown():
        live.stop()

    # Simple landing page with embedded MJPEG stream.
    @app.get("/", response_class=HTMLResponse)
    def index():
        return """
        <html>
          <head><title>Live Beam Inference</title></head>
          <body>
            <h2>Live Beam Inference</h2>
            <img src="/video" width="1280" />
            <p><a href="/status">/status</a></p>
          </body>
        </html>
        """

    # Generator for MJPEG streaming response.
    def frame_generator():
        while True:
            frame = live.get_annotated_jpeg()
            if frame is None:
                time.sleep(0.05)
                continue
            yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.03)

    # MJPEG video endpoint.
    @app.get("/video")
    def video():
        return StreamingResponse(
            frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    # JSON status endpoint.
    @app.get("/status")
    def status():
        return JSONResponse(live.get_status())

    return app


# CLI entry point for running live inference on Pi + ESP32.
def main():
    ap = argparse.ArgumentParser()
    # Cluster path for model checkpoint; update manually for your environment.
    ap.add_argument(
        "--model_path",
        type=str,
        default="models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth",
    )
    # ESP32 camera stream URL (change if device IP/port differs).
    ap.add_argument("--stream_url", type=str, default="http://10.42.0.38:81/stream")
    ap.add_argument(
        "--infer_interval", type=float, default=0.1, help="seconds between inferences"
    )
    ap.add_argument(
        "--low_to_high_delay",
        type=float,
        default=2.0,
        help="seconds to hold low before allowing low->high",
    )
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no_gpio", action="store_true")
    ap.add_argument("--pin_off_on", type=int, default=24)
    ap.add_argument("--pin_low_high", type=int, default=25)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"[DEVICE] {device}")

    live = LiveInference(
        stream_url=args.stream_url,
        model_path=args.model_path,
        device=device,
        infer_interval=args.infer_interval,
        low_to_high_delay=args.low_to_high_delay,
        gpio_enabled=not args.no_gpio,
        pin_off_on=args.pin_off_on,
        pin_low_high=args.pin_low_high,
    )
    live.start()

    app = build_app(live)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
