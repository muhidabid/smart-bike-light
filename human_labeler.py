"""Light ablation recorder UI with live stream controls."""

import csv
import datetime as dt
import os
import shutil
import threading
import time
from typing import Optional

import cv2
from flask import Flask, Response, jsonify, render_template_string, request

CAMERA_URL = "http://10.42.0.38:81/stream"
OUTPUT_DIR = "ablation"
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
LOG_PATH = os.path.join(OUTPUT_DIR, "record_log.csv")
FRAME_MAX_WAIT = 2.0
RECONNECT_WAIT = 2.5
STREAM_SLEEP = 0.02
VIDEO_FPS = 20.0

app = Flask(__name__)

frame_lock = threading.Lock()
latest_frame: Optional[object] = None
camera_ready = threading.Event()

record_lock = threading.Lock()
recording = False
record_deadline = 0.0
video_writer: Optional[cv2.VideoWriter] = None
current_video_name = ""
button_value = "off"


# Create output directories and initialize CSV log if missing.
def ensure_output_dirs() -> None:
    os.makedirs(VIDEO_DIR, exist_ok=True)
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", newline="") as f:
            csv.writer(f).writerow(["timestamp", "button_value", "video_file"])


# Append a single recording event to the CSV log.
def log_record_entry(video_name: str, mode_value: str) -> None:
    ensure_output_dirs()
    now = dt.datetime.utcnow().isoformat()
    with open(LOG_PATH, "a", newline="") as f:
        csv.writer(f).writerow([now, mode_value, video_name])


# Start a new timed recording session and initialize video writer.
def start_recording(duration_s: int) -> Optional[str]:
    if duration_s <= 0:
        return "Timer must be positive."
    if duration_s % 10 != 0:
        return "Timer must be a multiple of 10 seconds."
    if not camera_ready.is_set():
        return "Camera feed is not ready yet."
    with frame_lock:
        ref_frame = None if latest_frame is None else latest_frame.copy()
    if ref_frame is None:
        return "No frame captured yet."

    global recording, record_deadline, video_writer, current_video_name, button_value
    with record_lock:
        if recording:
            return "Recording already in progress."
        h, w = ref_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        ensure_output_dirs()
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"ablation_{ts}.avi"
        path = os.path.join(VIDEO_DIR, filename)
        writer = cv2.VideoWriter(path, fourcc, VIDEO_FPS, (w, h))
        if not writer.isOpened():
            return "Failed to open video writer."

        video_writer = writer
        recording = True
        record_deadline = time.time() + float(duration_s)
        current_video_name = filename
        button_value = "off"
    return None


# Stop recording and finalize the video/log entry.
def stop_recording(reason: str) -> Optional[str]:
    global recording, video_writer, current_video_name
    with record_lock:
        if not recording:
            return "No recording active."
        writer = video_writer
        video_writer = None
        recording = False
        target_name = current_video_name
        current_video_name = ""
    if writer is not None:
        try:
            writer.release()
        except Exception:
            pass
    log_record_entry(target_name, button_value)
    return None


# Update the current light-mode label during an active recording.
def update_button_value(new_value: str) -> Optional[str]:
    new_value = new_value.lower()
    if new_value not in {"low", "high", "off"}:
        return "Invalid button value."
    global button_value
    with record_lock:
        if not recording:
            return "Cannot change mode when not recording."
        button_value = new_value
    current_name = current_video_name
    if current_name:
        log_record_entry(current_name, button_value)
    return None


# Report available disk space for UI display.
def get_storage_status() -> dict:
    try:
        total, used, free = shutil.disk_usage("/")
    except Exception:
        return {"free_gb": None, "text": "Storage: unavailable"}
    total_gb = total / (1024**3)
    free_gb = free / (1024**3)
    percent = (free / total * 100.0) if total else 0.0
    return {
        "free_gb": free_gb,
        "text": f"Storage: {free_gb:.1f} GB free ({percent:.0f}% of {total_gb:.1f} GB)",
    }


# Write frame to disk if recording and auto-stop on timer expiry.
def handle_record_frame(frame) -> None:
    stop_due_timer = False
    with record_lock:
        if recording and video_writer is not None:
            video_writer.write(frame)
            if time.time() >= record_deadline:
                stop_due_timer = True
    if stop_due_timer:
        stop_recording("timer")


# Background loop to keep the latest camera frame and drive recording.
def capture_loop() -> None:
    cap: Optional[cv2.VideoCapture] = None
    while True:
        if cap is None or not cap.isOpened():
            try:
                cap = cv2.VideoCapture(CAMERA_URL, cv2.CAP_FFMPEG)
            except Exception:
                cap = cv2.VideoCapture(CAMERA_URL)
            time.sleep(0.1)
            continue

        ok, frame = cap.read()
        if not ok or frame is None:
            camera_ready.clear()
            cap.release()
            cap = None
            time.sleep(RECONNECT_WAIT)
            continue

        camera_ready.set()
        with frame_lock:
            global latest_frame
            latest_frame = frame
        handle_record_frame(frame)
        time.sleep(STREAM_SLEEP)


# Start background camera capture on import.
capture_thread = threading.Thread(target=capture_loop, daemon=True)
capture_thread.start()


HTML_TEMPLATE = """
<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\"/>
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>
  <title>Abelation Recorder</title>
  <style>
    :root{
      --bg:#04070f;
      --panel:#0d1324;
      --accent:#ff4d4f;
      --text:#f5f7ff;
      --muted:#9aa3c1;
      --button:#1a2140;
      --green:#38f2a9;
    }
    *{box-sizing:border-box;font-family:'Space Grotesk',sans-serif;}
    body{margin:0;background:radial-gradient(circle at top,#142042,#04070f 60%);color:var(--text);padding:18px;min-height:100vh;}
    .wrap{max-width:960px;margin:0 auto;display:flex;flex-direction:column;gap:18px;}
    h1{margin:0;font-size:1.8rem;letter-spacing:.02em;}
    .panel{background:var(--panel);border:1px solid rgba(255,255,255,.08);border-radius:24px;padding:18px;box-shadow:0 15px 35px rgba(0,0,0,.4);}
    .video-shell{position:relative;border-radius:22px;overflow:hidden;border:1px solid rgba(255,255,255,.08);min-height:360px;}
    .video-shell img{width:100%;height:100%;object-fit:cover;display:block;}
    .overlay{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:rgba(4,7,15,.7);font-weight:600;font-size:1.2rem;backdrop-filter:blur(3px);text-align:center;padding:0 24px;}
    .mode-pad{position:absolute;left:50%;bottom:24px;transform:translateX(-50%);display:flex;gap:10px;background:rgba(4,7,15,.82);border:1px solid rgba(255,255,255,.12);border-radius:999px;padding:10px 14px;box-shadow:0 10px 28px rgba(0,0,0,.45);}
    .mode-pad.hidden{display:none;}
    .mode-btn{border:none;padding:14px 28px;border-radius:999px;color:var(--text);background:transparent;font-weight:700;font-size:1.05rem;cursor:pointer;transition:background .15s, color .15s;min-width:96px;}
    .mode-btn.active{background:#fff;color:#05060c;}
    .controls{display:flex;flex-wrap:wrap;gap:14px;align-items:center;justify-content:space-between;}
    .timer{flex:1;min-width:240px;}
    .timer label{display:block;font-size:.9rem;color:var(--muted);margin-bottom:8px;letter-spacing:.05em;text-transform:uppercase;}
    .timer-control{display:flex;align-items:center;gap:14px;background:var(--button);border:1px solid rgba(255,255,255,.08);border-radius:999px;padding:10px 16px;width:max-content;box-shadow:0 8px 20px rgba(0,0,0,.35);}
    .timer-btn{width:54px;height:54px;border:none;border-radius:50%;background:rgba(255,255,255,.16);color:var(--text);font-size:1.35rem;font-weight:700;cursor:pointer;}
    .timer-value{font-weight:800;font-size:1.4rem;min-width:80px;text-align:center;}
    .start-btn{flex:1;min-width:220px;border:none;border-radius:22px;padding:22px;background:var(--accent);color:#fff;font-size:1.25rem;font-weight:800;text-transform:uppercase;cursor:pointer;box-shadow:0 16px 36px rgba(255,77,79,.55);}
    .start-btn:disabled{opacity:.4;cursor:not-allowed;}
    .stop-btn{flex:1;min-width:220px;border:none;border-radius:22px;padding:22px;background:#1f2937;color:#fff;font-size:1.2rem;font-weight:750;cursor:pointer;border:1px solid rgba(255,255,255,.18);box-shadow:0 16px 32px rgba(0,0,0,.45);}
    .stop-btn.hidden{display:none;}
    .status-grid{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px;}
    .status{flex:1;min-width:220px;font-size:1rem;color:var(--muted);text-align:center;padding:10px 12px;border-radius:14px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.06);}
    @media (max-width:640px){
      body{padding:12px;}
      .controls{flex-direction:column;}
      .timer-control{width:100%;justify-content:space-between;padding:12px;}
      .timer-btn{flex:1;height:60px;}
      .start-btn,.stop-btn{width:100%;}
      .mode-pad{width:calc(100% - 40px);flex-wrap:wrap;}
      .mode-btn{flex:1;min-width:40%;text-align:center;}
    }
  </style>
</head>
<body>
  <div class=\"wrap\">
    <div class=\"panel\">
      <h1>Ground Truth Collection</h1>
      <p style=\"color:var(--muted);margin:6px 0 14px;\">Monitor the camera feed, choose lighting state, and capture quick clips with one tap.</p>
      <div class=\"video-shell\">
        <img src=\"/video_feed\" alt=\"live feed\"/>
        <div class=\"overlay\" id=\"cameraOverlay\">Waiting for camera…</div>
        <div class=\"mode-pad hidden\" id=\"modePad\">
          <button class=\"mode-btn\" data-mode=\"low\">Low</button>
          <button class=\"mode-btn\" data-mode=\"high\">High</button>
          <button class=\"mode-btn\" data-mode=\"off\">Off</button>
        </div>
      </div>
      <div class=\"controls\" style=\"margin-top:16px;\">
        <div class=\"timer\" id=\"timerWrap\">
          <label>Timer (multiples of 10s)</label>
          <div class=\"timer-control\">
            <button class=\"timer-btn\" onclick=\"adjustTimer(-10)\">−</button>
            <div class=\"timer-value\" id=\"timerValue\">30s</div>
            <button class=\"timer-btn\" onclick=\"adjustTimer(10)\">+</button>
          </div>
        </div>
        <button class=\"start-btn\" id=\"startBtn\" onclick=\"startRecording()\">Start</button>
        <button class=\"stop-btn hidden\" id=\"stopBtn\" onclick=\"stopRecording()\">Stop</button>
      </div>
      <div class=\"status-grid\">
        <p class=\"status\" id=\"statusText\"></p>
        <p class=\"status\" id=\"storageText\">Storage: —</p>
      </div>
    </div>
  </div>
<script>
  let timerSeconds = 30;
  let recording = false;
  let cameraReady = false;

  const timerValue = document.getElementById('timerValue');
  const timerWrap = document.getElementById('timerWrap');
  const startBtn = document.getElementById('startBtn');
  const stopBtn = document.getElementById('stopBtn');
  const statusText = document.getElementById('statusText');
  const storageText = document.getElementById('storageText');
  const overlay = document.getElementById('cameraOverlay');
  const modePad = document.getElementById('modePad');

  function adjustTimer(delta){
    if(recording) return;
    let next = timerSeconds + delta;
    if(next < 10) next = 10;
    if(next > 300) next = 300;
    if(next % 10 !== 0) return;
    timerSeconds = next;
    timerValue.textContent = timerSeconds + 's';
  }

  async function startRecording(){
    try{
      startBtn.disabled = true;
      statusText.textContent = 'Preparing recording…';
      const r = await fetch('/start', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({duration: timerSeconds})
      });
      const j = await r.json();
      if(!j.ok){
        throw new Error(j.error || 'Start failed');
      }
      statusText.textContent = 'Recording…';
      await refreshState();
    }catch(err){
      statusText.textContent = err.message;
    }finally{
      startBtn.disabled = false;
    }
  }

  async function stopRecording(){
    try{
      stopBtn.disabled = true;
      const r = await fetch('/stop', {method:'POST'});
      const j = await r.json();
      if(!j.ok){
        throw new Error(j.error || 'Stop failed');
      }
      statusText.textContent = 'Recording saved to videos folder.';
      await refreshState();
    }catch(err){
      statusText.textContent = err.message;
    }finally{
      stopBtn.disabled = false;
    }
  }

  async function sendMode(mode){
    if(!recording) return;
    try{
      const r = await fetch('/mode', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({value: mode})
      });
      const j = await r.json();
      if(!j.ok){
        throw new Error(j.error || 'Mode update failed');
      }
      await refreshState();
    }catch(err){
      statusText.textContent = err.message;
    }
  }

  document.querySelectorAll('.mode-btn').forEach(btn => {
    btn.addEventListener('click', () => sendMode(btn.dataset.mode));
  });

  async function refreshState(){
    const r = await fetch('/state', {cache:'no-store'});
    const j = await r.json();
    recording = j.recording;
    cameraReady = j.camera_ready;

    startBtn.disabled = !cameraReady || recording;
    overlay.style.display = cameraReady ? 'none' : 'flex';

    if(recording){
      timerWrap.style.display = 'none';
      stopBtn.classList.remove('hidden');
      modePad.classList.remove('hidden');
      statusText.textContent = 'Recording… ' + Math.ceil(j.remaining_time) + 's left';
    }else{
      timerWrap.style.display = 'block';
      stopBtn.classList.add('hidden');
      modePad.classList.add('hidden');
    }

    document.querySelectorAll('.mode-btn').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.mode === j.button_value);
    });

    storageText.textContent = j.storage || 'Storage: —';
  }

  setInterval(refreshState, 800);
  refreshState();
</script>
</body>
</html>
"""


# Serve the single-page recorder UI.
@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


# Stream the latest camera frame as an MJPEG feed.
@app.route("/video_feed")
def video_feed():
    def stream():
        while True:
            with frame_lock:
                frame = None if latest_frame is None else latest_frame.copy()
            if frame is None:
                time.sleep(0.1)
                continue
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                continue
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
            time.sleep(0.08)

    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


# Poll current recording state for the UI.
@app.route("/state")
def state():
    with record_lock:
        rec = recording
        remaining = max(0.0, record_deadline - time.time()) if rec else 0.0
        mode_value = button_value
        storage = get_storage_status()
    return jsonify(
        {
            "recording": rec,
            "camera_ready": camera_ready.is_set(),
            "remaining_time": remaining,
            "button_value": mode_value,
            "storage": storage["text"],
            "storage_free_gb": storage["free_gb"],
        }
    )


# Start recording for the requested duration.
@app.route("/start", methods=["POST"])
def start_endpoint():
    data = request.get_json(silent=True) or {}
    duration = int(data.get("duration", 30))
    error = start_recording(duration)
    if error:
        return jsonify({"ok": False, "error": error}), 400
    return jsonify({"ok": True})


# Stop the current recording early.
@app.route("/stop", methods=["POST"])
def stop_endpoint():
    error = stop_recording("manual")
    if error:
        return jsonify({"ok": False, "error": error}), 400
    return jsonify({"ok": True})


# Update the UI-selected light mode for labeling.
@app.route("/mode", methods=["POST"])
def mode_endpoint():
    data = request.get_json(silent=True) or {}
    value = data.get("value", "")
    error = update_button_value(str(value))
    if error:
        return jsonify({"ok": False, "error": error}), 400
    return jsonify({"ok": True})


if __name__ == "__main__":
    ensure_output_dirs()
    app.run(host="0.0.0.0", port=7000, debug=False)
