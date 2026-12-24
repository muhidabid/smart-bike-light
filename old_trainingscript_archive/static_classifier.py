import cv2
import os
import glob
from live_classifier_testing import (
    RealTimeLightingClassifier,
    FaceDetector,
    CarDetector,
    LightController,
)
import torch


class StaticImageProcessor:
    def __init__(
        self,
        model_path="models/lighting_classifier_smooth.pth",
        face_model_path="yolov8n-face.pt",
        car_model_path="car-front-back.pt",
        device="cpu",
        target_height=720,
    ):
        self.lighting_classifier = RealTimeLightingClassifier(model_path, device=device)
        self.face_detector = FaceDetector(face_model_path)
        self.car_detector = CarDetector(car_model_path)
        self.light_controller = LightController()
        self.target_height = target_height

    # Resize while preserving aspect ratio to target height.
    def resize_frame_720p(self, frame):
        height, width = frame.shape[:2]

        aspect_ratio = width / height
        new_width = int(self.target_height * aspect_ratio)

        resized_frame = cv2.resize(
            frame, (new_width, self.target_height), interpolation=cv2.INTER_AREA
        )
        return resized_frame

    # Run lighting + detection models on a single image.
    def process_image(self, image_path):
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not load image {image_path}")
            return None

        frame = self.resize_frame_720p(frame)

        lighting_pred = self.lighting_classifier.predict_frame(frame)
        faces = self.face_detector.detect_faces(frame)
        cars = self.car_detector.detect_cars(frame)
        face_detected = len(faces) > 0
        car_front_detected = any("front" in label for (_, label, _) in cars)
        self.light_controller.update(
            lighting_pred["class_name"], face_detected, car_front_detected
        )

        annotated = frame.copy()
        annotated = self.lighting_classifier.draw_prediction(annotated, lighting_pred)

        for (x1, y1, x2, y2), conf in faces:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 4)
            cv2.putText(
                annotated,
                f"Human {conf:.0%}",
                (x1, y1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        for (x1, y1, x2, y2), label, conf in cars:
            color = (255, 255, 0) if "front" in label else (255, 100, 100)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4)
            cv2.putText(
                annotated,
                f"{label} {conf:.0%}",
                (x1, y1 - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

        annotated = self.light_controller.draw_status(annotated)

        return annotated, {
            "lighting": lighting_pred,
            "faces": faces,
            "cars": cars,
            "light_state": self.light_controller.state,
            "image_size": f"{annotated.shape[1]}x{annotated.shape[0]}",
        }


# Batch-process a folder of images and write annotated outputs.
def process_folder(
    input_folder="./test_images",
    output_folder="./output",
    model_path="models/lighting_classifier_smooth.pth",
    face_model_path="yolov8n-face.pt",
    car_model_path="car-front-back.pt",
    target_height=720,
):

    os.makedirs(output_folder, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    processor = StaticImageProcessor(
        model_path, face_model_path, car_model_path, device, target_height
    )

    image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff", "*.tif"]

    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(input_folder, ext)))
        image_files.extend(glob.glob(os.path.join(input_folder, ext.upper())))

    if not image_files:
        print(f"No images found in {input_folder}")
        print(
            f"Supported formats: {', '.join([ext.replace('*', '') for ext in image_extensions])}"
        )
        return

    print(f"Found {len(image_files)} images to process")
    print(f"All images will be resized to {target_height}p (maintaining aspect ratio)")

    for i, image_path in enumerate(image_files):
        print(f"Processing {i+1}/{len(image_files)}: {os.path.basename(image_path)}")

        result, detection_info = processor.process_image(image_path)

        if result is not None:
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            output_path = os.path.join(output_folder, f"{base_name}_processed.jpg")

            cv2.imwrite(output_path, result)

            print(f"  - Output size: {detection_info['image_size']}")
            print(
                f"  - Lighting: {detection_info['lighting']['class_name']} "
                f"({detection_info['lighting']['confidence']:.1%})"
            )
            print(f"  - Faces detected: {len(detection_info['faces'])}")
            print(f"  - Cars detected: {len(detection_info['cars'])}")
            print(f"  - Light state: {detection_info['light_state']}")
            print(f"  - Saved: {output_path}")
        else:
            print(f"  - Failed to process {image_path}")

        print()

    processor.light_controller.led_controller.set_light_state("OFF")
    print(f"Processing complete! Results saved to {output_folder}")


# CLI entry point for static image processing.
def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Process static images with bike light detection system"
    )
    parser.add_argument(
        "--input",
        "-i",
        default="./test_images",
        help="Input folder containing images (default: ./test_images)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="./output",
        help="Output folder for processed images (default: ./output)",
    )
    parser.add_argument(
        "--lighting-model",
        default="models/lighting_classifier_smooth.pth",
        help="Path to lighting classifier model",
    )
    parser.add_argument(
        "--face-model", default="yolov8n-face.pt", help="Path to face detection model"
    )
    parser.add_argument(
        "--car-model", default="car-front-back.pt", help="Path to car detection model"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Target height for output images (default: 720)",
    )

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input folder '{args.input}' does not exist")
        print(
            "Please create the folder and add some images, or specify a different path with --input"
        )
        return

    process_folder(
        input_folder=args.input,
        output_folder=args.output,
        model_path=args.lighting_model,
        face_model_path=args.face_model,
        car_model_path=args.car_model,
        target_height=args.height,
    )


if __name__ == "__main__":
    main()
