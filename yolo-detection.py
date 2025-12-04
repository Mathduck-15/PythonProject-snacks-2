from ultralytics import YOLO
import cv2

model = YOLO("..runs/detect/train/weights/best.pt")
result = model("images/1.png", show=True)
cv2.waitKey(0)