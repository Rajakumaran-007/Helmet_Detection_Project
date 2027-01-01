import cv2
import math
from pathlib import Path
from ultralytics import YOLO

# Load YOLO model with custom weights
project_dir = Path(__file__).resolve().parent
yolo_model = YOLO(str(project_dir / "weights" / "best.pt"))

# Define class names
class_labels = ['With Helmet', 'Without Helmet']

# Load the image
image_path = str(project_dir / "media" / "BikesHelmets80_png_jpg.rf.a112f57fed2c1f3d72c2caf4d9c24180.jpg")
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Could not read image: {image_path}")

# Perform object detection
results = yolo_model(img)

# Loop through the detections and draw bounding boxes
for r in results:
    boxes = r.boxes
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        conf = math.ceil((box.conf[0] * 100)) / 100
        cls = int(box.cls[0])

        if conf > 0.1:
            label = f'{class_labels[cls]} {conf}'
            cv2.putText(img, label, (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1, cv2.LINE_AA)

            # Display the image with detections
cv2.imshow("Image", img)

# Close window when 'q' button is pressed
while True:
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
cv2.waitKey(1)