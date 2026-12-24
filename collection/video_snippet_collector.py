import cv2
import threading
import os
from collections import deque
from datetime import datetime

# Capture settings for short pre/post-trigger clips.
FPS = 10
PRE_EVENT_SECONDS = 2
POST_EVENT_SECONDS = 2
BUFFER_SIZE = FPS * PRE_EVENT_SECONDS
RECORD_DURATION = PRE_EVENT_SECONDS + POST_EVENT_SECONDS
# Output directory for saved frame sequences.
SAVE_PATH = "./snippets"
os.makedirs(SAVE_PATH, exist_ok=True)


frame_buffer = deque(maxlen=BUFFER_SIZE)
recording = False
lock = threading.Lock()


# Generate a filesystem-friendly timestamp.
def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# Block on user input to simulate a hardware trigger.
def simulate_switch_trigger():
    while True:
        print("[DEBUG] Waiting for switch simulation input...")
        input("Press Enter to simulate high-beam switch...\n")
        with lock:
            global recording
            if not recording:
                recording = True
                print("[DEBUG] Switch event triggered!")


# Save frames as individual JPGs under a timestamped folder.
def save_frames(frames, prefix):
    timestamp = get_timestamp()
    folder_path = os.path.join(SAVE_PATH, f"{prefix}_{timestamp}")
    os.makedirs(folder_path, exist_ok=True)
    print(f"[DEBUG] Saving {len(frames)} frames to {folder_path}...")

    for idx, frame in enumerate(frames):
        frame_filename = os.path.join(folder_path, f"frame_{idx:04d}.jpg")
        cv2.imwrite(frame_filename, frame)

    print(f"[INFO] Saved {len(frames)} frames as .jpg images in {folder_path}")


# Main loop: buffer frames, react to trigger, and save snippets.
def main():
    global recording
    print("[DEBUG] Starting video capture...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    if not cap.isOpened():
        print("[ERROR] Could not open camera.")
        return

    print("[DEBUG] Starting input thread...")
    threading.Thread(target=simulate_switch_trigger, daemon=True).start()

    post_frames = []
    post_counter = 0
    print("[DEBUG] Entering main loop. Press 'q' in the video window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame from webcam.")
            break

        frame_buffer.append(frame)

        with lock:
            if recording:
                if post_counter == 0:
                    pre_event_frames = list(frame_buffer)
                    print(
                        "[INFO] High-beam switch detected. Collecting post-event frames..."
                    )

                post_frames.append(frame)
                post_counter += 1

                if post_counter >= POST_EVENT_SECONDS * FPS:
                    all_frames = pre_event_frames + post_frames
                    print(f"[DEBUG] Total frames collected: {len(all_frames)}")
                    save_frames(all_frames, prefix="switch_event")
                    recording = False
                    post_frames.clear()
                    post_counter = 0
                    print("[INFO] Ready for next trigger.")
            else:
                cv2.imshow("Live Feed (Press 'q' to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[DEBUG] Quit command received.")
                    break

    print("[DEBUG] Releasing resources...")
    cap.release()
    cv2.destroyAllWindows()
    print("[DEBUG] Shutdown complete.")


if __name__ == "__main__":
    main()
