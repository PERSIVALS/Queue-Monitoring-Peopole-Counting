# 👥 Real-Time Queue Monitoring & People Counter

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![YOLO](https://img.shields.io/badge/YOLO-Object%20Detection-00FFFF?style=flat-square)](https://github.com/ultralytics)

Sistem *computer vision* cerdas berbasis deteksi objek dan pelacakan *real-time* untuk menganalisis arus pengunjung dua arah (masuk/keluar) serta mendeteksi penumpukan antrean di area publik dan retail.

---

## 📌 Latar Belakang Masalah
Pemantauan antrean dan jumlah pengunjung secara manual sering kali lambat, rawan kesalahan pencatatan, dan menyulitkan pengaturan kapasitas ruang secara optimal. Proyek ini hadir sebagai solusi otomatisasi analisis kepadatan lalu lintas manusia secara visual dan terukur secara *real-time*.

## 🚀 Fitur Utama
- **Penghitungan Dua Arah (Bidirectional Counting):** Mendeteksi dan menghitung orang yang melintasi garis batas virtual (ROI Line) baik arah masuk maupun keluar.
- **Centroid Tracking:** Melacak objek orang secara stabil antarframing kamera untuk meminimalkan salah hitung (*double counting*).
- **Estimasi Waktu Antre:** Memberikan metrik perkiraan waktu tunggu berdasarkan tingkat kepadatan antrean.
- **Tampilan Telemetri Visual:** Menampilkan kotak pembatas (*bounding box*), titik pusat objek, dan status hitungan langsung pada layar pemantauan.

## 🛠️ Teknologi & Arsitektur
- **Bahasa Pemrograman:** Python
- **Pustaka Utama:** OpenCV, NumPy, SciPy
- **Model Deteksi:** YOLO (*You Only Look Once*) / Algoritma Deteksi Objek Deep Learning
- **Metode Pelacakan:** *Centroid Tracking* & *Euclidean Distance Matching*

## ⚙️ Cara Menjalankan

1. **Clone repositori:**
   ```bash
   git clone [https://github.com/PERSIVALS/Queue-Monitoring-Peopole-Counting.git](https://github.com/PERSIVALS/Queue-Monitoring-Peopole-Counting.git)
   cd Queue-Monitoring-Peopole-Counting
