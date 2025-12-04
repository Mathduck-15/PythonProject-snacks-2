from ultralytics import YOLO

model = YOLO("yolo12n.pt")

result = model.train(data="config.yaml", epochs=100)