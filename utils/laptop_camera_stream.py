import logging
import time

import cv2
from flask import Flask, Response

# Local camera index (0 for default webcam).
CAMERA_INDEX = 0
HOST = "0.0.0.0"
PORT = 8080
STREAM_PATH = "/stream"
JPEG_QUALITY = 80
TARGET_FPS = 15.0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480


logger = logging.getLogger("camera_stream")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

app = Flask(__name__)


# Open the camera and apply optional resolution settings.
def _open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    if FRAME_WIDTH:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    if FRAME_HEIGHT:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    return cap


# Yield MJPEG frames from the local camera.
def _frame_generator():
    cap = _open_camera(CAMERA_INDEX)
    if not cap.isOpened():
        logger.error("Could not open camera index %s", CAMERA_INDEX)
        return

    min_interval = 1.0 / TARGET_FPS if TARGET_FPS > 0 else 0.0
    last_time = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            now = time.time()
            if min_interval > 0:
                sleep_s = min_interval - (now - last_time)
                if sleep_s > 0:
                    time.sleep(sleep_s)
            last_time = time.time()

            ok, buffer = cv2.imencode(
                ".jpg",
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)],
            )
            if not ok:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
    finally:
        cap.release()


# MJPEG streaming endpoint.
@app.route(STREAM_PATH)
def stream():
    return Response(
        _frame_generator(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# Simple health check endpoint.
@app.route("/health")
def health():
    return "ok"


# CLI entry point: run the local MJPEG stream server.
def main():
    logger.info("Starting camera stream at http://%s:%s%s", HOST, PORT, STREAM_PATH)
    app.run(host=HOST, port=PORT, debug=False, threaded=True)


if __name__ == "__main__":
    main()
