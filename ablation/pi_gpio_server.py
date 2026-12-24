#!/usr/bin/env python3
"""Minimal GPIO HTTP server for remote control (stdlib only)."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

try:
    from gpiozero import DigitalOutputDevice
except Exception:  # pragma: no cover - runtime availability depends on device
    DigitalOutputDevice = None


HOST = "0.0.0.0"
PORT = 8840
PIN_OFF_ON = 24
PIN_LOW_HIGH = 25


class GPIOController:
    def __init__(
        self, pin_off_on: int = 24, pin_low_high: int = 25, enabled: bool = True
    ):
        self.enabled = enabled and DigitalOutputDevice is not None
        self.pin_off_on = pin_off_on
        self.pin_low_high = pin_low_high
        self.off_on = None
        self.low_high = None

        if self.enabled:
            self.off_on = DigitalOutputDevice(self.pin_off_on, active_high=False)
            self.low_high = DigitalOutputDevice(self.pin_low_high, active_high=True)
        elif enabled and DigitalOutputDevice is None:
            print("[GPIO] gpiozero not available; GPIO control disabled.")

    def apply_class(self, cls_idx: int):
        if not self.enabled:
            return

        if cls_idx == 0:  # off
            self.off_on.on()
            self.low_high.off()
        elif cls_idx == 1:  # low
            self.off_on.off()
            self.low_high.off()
        else:  # high
            self.off_on.off()
            self.low_high.on()

    def cleanup(self):
        if not self.enabled:
            return
        try:
            self.off_on.off()
            self.low_high.off()
        except Exception:
            pass


GPIO = GPIOController(PIN_OFF_ON, PIN_LOW_HIGH, enabled=True)


class Handler(BaseHTTPRequestHandler):
    def _json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/apply":
            qs = parse_qs(parsed.query or "")
            cls = qs.get("cls", [None])[0]
            beam = qs.get("beam", [None])[0]
            if cls is not None:
                try:
                    cls_idx = int(cls)
                    cls_idx = max(0, min(2, cls_idx))
                except Exception:
                    return self._json(400, {"ok": False, "error": "bad cls"})
            elif beam is not None:
                beam = str(beam).lower()
                cls_idx = {"off": 0, "low": 1, "high": 2}.get(beam, None)
                if cls_idx is None:
                    return self._json(400, {"ok": False, "error": "bad beam"})
            else:
                return self._json(400, {"ok": False, "error": "missing cls/beam"})

            GPIO.apply_class(cls_idx)
            return self._json(200, {"ok": True, "applied": cls_idx})

        if parsed.path == "/status":
            return self._json(
                200,
                {
                    "ok": True,
                    "enabled": GPIO.enabled,
                    "pin_off_on": GPIO.pin_off_on,
                    "pin_low_high": GPIO.pin_low_high,
                },
            )

        return self._json(200, {"ok": True, "msg": "GPIO server running"})

    def log_message(self, _fmt, *_args):
        return


def main():
    httpd = HTTPServer((HOST, PORT), Handler)
    print(f"[GPIO] Serving on {HOST}:{PORT}")
    try:
        httpd.serve_forever()
    finally:
        GPIO.cleanup()


if __name__ == "__main__":
    main()
