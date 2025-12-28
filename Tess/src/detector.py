from ultralytics import YOLO
import numpy as np

class Detector:
    def __init__(self, weights_path, confidence_threshold):
        print(f"Menginisialisasi model YOLO dari: {weights_path}")
        # Memuat model YOLO
        self.model = YOLO(weights_path)
        self.conf_thresh = confidence_threshold

    def detect(self, frame):
        """
        Melakukan deteksi objek (orang) pada frame.
        Mengembalikan list bounding box dan confidence score.
        """
        results = self.model(frame, verbose=False, conf=self.conf_thresh)
        detections = []
        
        # Proses hasil deteksi
        for r in results:
            # Filter hanya untuk kelas 'person' (kelas 0 di COCO)
            boxes = r.boxes.data.cpu().numpy()
            for box in boxes:
                x1, y1, x2, y2, conf, cls = box
                if int(cls) == 0:  # 0 adalah indeks untuk 'person' pada dataset COCO
                    bbox = [int(x1), int(y1), int(x2), int(y2)]
                    detections.append({
                        "bbox": bbox,
                        "confidence": conf
                    })
        return detections

    @staticmethod
    def get_centroid(bbox):
        """Menghitung centroid (titik tengah bawah) dari bbox."""
        x1, y1, x2, y2 = bbox
        # Mengambil titik tengah bawah (lebih baik merepresentasikan posisi orang)
        center_x = int((x1 + x2) / 2)
        center_y = int(y2) 
        return (center_x, center_y)