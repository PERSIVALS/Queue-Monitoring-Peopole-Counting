from ultralytics import YOLO
import os

model = YOLO("yolov8n.pt")

image_dir = r"D:\KULIAH INFORMATIKA\Semester 5\Computer Vison\Tess\Tess\dataset\images\train"
label_dir = r"D:\KULIAH INFORMATIKA\Semester 5\Computer Vison\Tess\Tess\dataset\labels\train"

os.makedirs(label_dir, exist_ok=True)

results = model.predict(source=image_dir, save=False)

for result in results:
    img_name = os.path.splitext(os.path.basename(result.path))[0]
    label_path = os.path.join(label_dir, img_name + ".txt")

    with open(label_path, "w") as f:
        if result.boxes is not None:
            for box in result.boxes:
                cls = int(box.cls)
                x, y, w, h = box.xywhn[0].tolist()
                f.write(f"{cls} {x} {y} {w} {h}\n")
