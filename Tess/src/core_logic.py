import time
from collections import deque
from scipy.spatial.distance import euclidean

class CoreLogic:
    def __init__(self, config):
        self.config = config
        self.people_in = 0
        self.people_out = 0
        
        # Pelacakan Waktu Antrian
        # {ID: {'start_time': timestamp, 'is_queuing': True/False, 'still_frames': 0}}
        self.queue_status = {}
        self.queue_times = deque(maxlen=100) # Simpan 100 waktu antrian terakhir
    
    def check_line_crossing(self, ID, current_centroid):
        """Cek apakah objek melintasi garis virtual."""
        line_x = self.config['line_crossing']['line_x']
        
        if ID not in self.tracker.objects:
            return None # ID baru, tidak bisa cek perlintasan

        history = self.tracker.objects[ID]['history']
        if len(history) < 2:
            return None # Belum ada posisi sebelumnya
            
        x_old, y_old = history[-1] # Posisi sebelum frame ini
        x_new, y_new = current_centroid
        
        # Cek perlintasan: Posisi lama dan baru berada di sisi berlawanan dari garis X
        if (x_old < line_x and x_new >= line_x):
            # Bergerak dari KIRI ke KANAN
            direction = "IN" if self.config['line_crossing']['side_in'] == "RIGHT" else "OUT"
            return direction
            
        elif (x_old > line_x and x_new <= line_x):
            # Bergerak dari KANAN ke KIRI
            direction = "OUT" if self.config['line_crossing']['side_in'] == "RIGHT" else "IN"
            return direction
            
        return None

    def update_people_count(self, tracked_objects, tracker_instance):
        """Memproses perlintasan dan memperbarui hitungan."""
        self.tracker = tracker_instance # Simpan referensi tracker untuk akses history
        
        for ID, bbox, centroid in tracked_objects:
            direction = self.check_line_crossing(ID, centroid)
            
            if direction == "IN":
                self.people_in += 1
            elif direction == "OUT":
                self.people_out += 1
                
    def get_people_in_room(self):
        return self.people_in - self.people_out
    
    # --- Queue Monitoring Logic ---

    def is_in_queue_zone(self, centroid):
        """Cek apakah centroid berada di zona antrian."""
        zone = self.config['queue_zone']
        x, y = centroid
        return (zone['x_min'] < x < zone['x_max'] and 
                zone['y_min'] < y < zone['y_max'])

    def update_queue_status(self, tracked_objects, tracker_instance):
        """Mengelola status antrian (Mulai antri, Selesai antri)."""
        
        for ID, bbox, centroid in tracked_objects:
            is_in_zone = self.is_in_queue_zone(centroid)

            if ID not in self.queue_status:
                self.queue_status[ID] = {'start_time': None, 'is_queuing': False, 'still_frames': 0}
            
            status = self.queue_status[ID]

            # 1. Cek Gerakan (Status 'Still')
            history = tracker_instance.objects[ID]['history']
            is_moving = False
            if len(history) > 1:
                # Cek pergerakan (misalnya, jika jarak antara 2 frame terakhir > 5 piksel)
                if euclidean(history[-1], history[-2]) > 5:
                    is_moving = True
            
            # 2. Logika Status Antrian
            if is_in_zone and not is_moving:
                status['still_frames'] += 1
                
                # Mulai Antri (jika diam selama ambang batas frame)
                if status['still_frames'] >= self.config['queue_zone']['still_threshold_frames'] and not status['is_queuing']:
                    status['is_queuing'] = True
                    status['start_time'] = time.time()
            
            elif status['is_queuing'] and not is_in_zone:
                # Selesai Antri (Keluar dari zona setelah mengantri)
                end_time = time.time()
                wait_time = end_time - status['start_time']
                self.queue_times.append(wait_time)
                
                # Reset status
                self.queue_status[ID] = {'start_time': None, 'is_queuing': False, 'still_frames': 0}
            
            else:
                # Jika di zona tapi bergerak, atau tidak di zona sama sekali, reset frame diam
                status['still_frames'] = 0

    def get_queue_metrics(self):
        """Mengembalikan metrik antrian (panjang antrian dan rata-rata waktu tunggu)."""
        queue_length = sum(1 for status in self.queue_status.values() if status['is_queuing'])
        
        avg_wait_time = 0
        if self.queue_times:
            avg_wait_time = sum(self.queue_times) / len(self.queue_times)
            
        return queue_length, avg_wait_time