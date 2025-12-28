import os
import cv2
import json
from detector import Detector
from tracker import Tracker
from core_logic import CoreLogic

# 1. Muat Konfigurasi
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
config_path = os.path.join(base_dir, 'config.json')

try:
    with open(config_path, 'r') as f:
        config = json.load(f)
except FileNotFoundError:
    print(f"Error: config.json tidak ditemukan di {config_path}")
    exit()

# 2. Inisialisasi Komponen Utama
yolo_weights_full_path = os.path.join(base_dir, config['yolo_weights_path'])
detector = Detector(yolo_weights_full_path, config['confidence_threshold'])
tracker = Tracker()
logic = CoreLogic(config)

# 3. Pilih Sumber Video / Kamera
print(f"Sumber video di config: {config['video_source']} (0 biasanya webcam utama)")
user_source = input("Masukkan index kamera (0,1,2,...) atau kosong untuk pakai nilai di atas: ").strip()

if user_source != "":
    try:
        config['video_source'] = int(user_source)
    except ValueError:
        config['video_source'] = user_source

# 4. Setup Video Stream
cap = cv2.VideoCapture(config['video_source'])
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print(f"Error: Gagal membuka sumber video {config['video_source']}")
    exit()

print("Sistem siap. Tekan 'q' untuk keluar.")

overlays_initialized = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Inisialisasi posisi garis dan queue zone
    if not overlays_initialized:
        height, width, _ = frame.shape

        # Garis IN/OUT di tengah frame
        line_x = width // 2
        config['line_crossing']['line_x'] = line_x

        # QUEUE ZONE = seluruh area OUT
        zone = config['queue_zone']
        side_in = config['line_crossing']['side_in']
        
        if side_in == "RIGHT":
            # Jika IN di kanan, maka OUT (queue zone) = seluruh area KIRI
            x_min = 0
            x_max = line_x
        else:
            # Jika IN di kiri, maka OUT (queue zone) = seluruh area KANAN
            x_min = line_x
            x_max = width
        
        # Queue zone memenuhi seluruh tinggi frame
        y_min = 0
        y_max = height

        zone['x_min'] = x_min
        zone['x_max'] = x_max
        zone['y_min'] = y_min
        zone['y_max'] = y_max

        print(f"\n=== Konfigurasi Zona ===")
        print(f"Ukuran frame: {width}x{height}")
        print(f"Garis IN/OUT di x={line_x}")
        print(f"Side IN: {side_in}")
        print(f"Queue Zone (OUT area): x({x_min}-{x_max}), y({y_min}-{y_max})")
        print(f"Logika: Orang di OUT zone = ANTRI, masuk IN zone = TIDAK ANTRI, keluar lagi = KELUAR")

        overlays_initialized = True

    # 4. Deteksi Objek
    detections = detector.detect(frame)
    
    # 5. Pelacakan Objek
    tracked_objects = tracker.update(detections)

    # 6. Logika Core
    logic.update_people_count(tracked_objects, tracker)
    logic.update_queue_status(tracked_objects, tracker)
    
    queue_length, avg_wait_time = logic.get_queue_metrics()

    # 7. Visualisasi
    height, width, _ = frame.shape
    line_x = config['line_crossing']['line_x']
    side_in = config['line_crossing']['side_in']

    # Gambar area IN dan OUT dengan warna semi-transparan
    overlay = frame.copy()
    
    if side_in == "RIGHT":
        # Area OUT (kiri) = Queue Zone = merah muda
        cv2.rectangle(overlay, (0, 0), (line_x, height), (147, 20, 255), -1)
        # Area IN (kanan) = hijau
        cv2.rectangle(overlay, (line_x, 0), (width, height), (0, 255, 0), -1)
        
        # Label area
        cv2.putText(frame, "OUT ZONE", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (147, 20, 255), 3)
        cv2.putText(frame, "(QUEUE)", (20, 85), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (147, 20, 255), 2)
        cv2.putText(frame, "IN ZONE", (line_x + 20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
    else:
        # Area IN (kiri) = hijau
        cv2.rectangle(overlay, (0, 0), (line_x, height), (0, 255, 0), -1)
        # Area OUT (kanan) = Queue Zone = merah muda
        cv2.rectangle(overlay, (line_x, 0), (width, height), (147, 20, 255), -1)
        
        # Label area
        cv2.putText(frame, "IN ZONE", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
        cv2.putText(frame, "OUT ZONE", (line_x + 20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (147, 20, 255), 3)
        cv2.putText(frame, "(QUEUE)", (line_x + 20, 85), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (147, 20, 255), 2)
    
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

    # Garis IN/OUT (lebih tebal dan jelas)
    cv2.line(frame, (line_x, 0), (line_x, height), (255, 255, 255), 4)
    cv2.putText(frame, "LINE", (line_x - 60, height - 20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Gambar tracked objects
    for ID, bbox, centroid in tracked_objects:
        x1, y1, x2, y2 = bbox
        color = (0, 255, 0)
        
        q_status = logic.queue_status.get(ID, {'is_queuing': False})
        if q_status['is_queuing']:
            color = (0, 165, 255)
            cv2.putText(frame, "QUEUING", (x1, y1 - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, centroid, 5, color, -1)
        cv2.putText(frame, f"ID: {ID}", (x1, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Metrik
    people_in_room = logic.get_people_in_room()
    
    # Background untuk teks (agar lebih mudah dibaca)
    cv2.rectangle(frame, (5, 5), (400, 180), (0, 0, 0), -1)
    
    cv2.putText(frame, f"IN/OUT: {logic.people_in}/{logic.people_out}", 
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"TOTAL DI RUANGAN: {people_in_room}", 
                (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"ANTRIAN: {queue_length}", 
                (15, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"AVG WAITING: {avg_wait_time:.2f}s", 
                (15, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    cv2.imshow("People Counter & Queue Monitor", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 8. Clean up
cap.release()
cv2.destroyAllWindows()
print("Sistem dihentikan.")