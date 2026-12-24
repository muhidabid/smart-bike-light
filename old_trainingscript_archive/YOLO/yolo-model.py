from ultralytics import YOLO
import cv2

# YOLOv8n checkpoint (downloaded by ultralytics if missing).
model = YOLO("yolov8n.pt")
# Webcam index (0 = default camera).
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    results = model(frame)
    annotated = results[0].plot()

    cv2.imshow("YOLOv8 Nano Webcam Test", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
