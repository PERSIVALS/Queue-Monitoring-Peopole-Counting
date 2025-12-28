import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import euclidean
from detector import Detector

class Tracker:
    def __init__(self):
        self.next_id = 0
        # Struktur: {ID: {'centroid': (x, y), 'history': [(x_old, y_old), ...], 'missed': 0}}
        self.objects = {}
        self.max_missed_frames = 15 # Hapus objek jika terlewat 15 frame

    def update(self, detections):
        """Mencocokkan deteksi baru dengan objek yang sudah dilacak."""
        
        # 1. Jika tidak ada objek yang dilacak, inisialisasi semua deteksi baru
        if not self.objects:
            for det in detections:
                centroid = Detector.get_centroid(det['bbox'])
                self.objects[self.next_id] = {'centroid': centroid, 'history': [centroid], 'missed': 0, 'bbox': det['bbox']}
                self.next_id += 1
            return [(ID, self.objects[ID]['bbox'], self.objects[ID]['centroid']) for ID in self.objects]

        # 2. Persiapan Matriks Jarak
        tracked_centroids = np.array([obj['centroid'] for obj in self.objects.values()])
        detected_centroids = np.array([Detector.get_centroid(det['bbox']) for det in detections])

        if len(detected_centroids) == 0:
            # Tidak ada deteksi, tandai semua objek sebagai 'missed'
            for obj_data in self.objects.values():
                obj_data['missed'] += 1
            self.cleanup()
            return [(ID, self.objects[ID]['bbox'], self.objects[ID]['centroid']) for ID in self.objects]
            
        # Matriks jarak (misalnya, menggunakan jarak Euclidean)
        distance_matrix = np.zeros((len(tracked_centroids), len(detected_centroids)))
        for i, tracked_c in enumerate(tracked_centroids):
            for j, detected_c in enumerate(detected_centroids):
                distance_matrix[i, j] = euclidean(tracked_c, detected_c)

        # 3. Matching menggunakan Hungarian Algorithm
        row_ind, col_ind = linear_sum_assignment(distance_matrix)
        
        # 4. Memperbarui Objek yang Cocok
        object_ids = list(self.objects.keys())
        for r, c in zip(row_ind, col_ind):
            if distance_matrix[r, c] < 50:  # Batas maksimum jarak cocok (tuneable)
                obj_id = object_ids[r]
                new_centroid = detected_centroids[c]
                
                self.objects[obj_id]['history'].append(self.objects[obj_id]['centroid']) # Simpan posisi lama
                self.objects[obj_id]['centroid'] = new_centroid
                self.objects[obj_id]['bbox'] = detections[c]['bbox']
                self.objects[obj_id]['missed'] = 0
                
        # 5. Mendaftarkan Deteksi Baru (yang tidak cocok)
        unmatched_detections = set(range(len(detections))) - set(col_ind)
        for i in unmatched_detections:
            centroid = detected_centroids[i]
            self.objects[self.next_id] = {'centroid': centroid, 'history': [centroid], 'missed': 0, 'bbox': detections[i]['bbox']}
            self.next_id += 1

        # 6. Menandai dan Menghapus Objek yang Terlewat
        # Gunakan jumlah objek yang lama (object_ids) agar indeks tetap konsisten
        unmatched_tracked = set(range(len(object_ids))) - set(row_ind)
        for i in unmatched_tracked:
            obj_id = object_ids[i]
            self.objects[obj_id]['missed'] += 1
            
        self.cleanup()
        
        # Mengembalikan data pelacakan yang terstruktur
        output = [(ID, self.objects[ID]['bbox'], self.objects[ID]['centroid']) for ID in self.objects]
        return output

    def cleanup(self):
        """Menghapus objek yang terlewat terlalu banyak frame."""
        ids_to_delete = [ID for ID,  data in self.objects.items() if data['missed'] > self.max_missed_frames]
        for ID in ids_to_delete:
            del self.objects[ID]