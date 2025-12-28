"""
Script untuk mengekstrak frames dari video menjadi dataset images.
Gunakan script ini untuk membuat dataset dari video rekaman Anda.
"""

import cv2
import os
from pathlib import Path

def extract_frames(video_path, output_dir, frame_interval=30, max_frames=None):
    """
    Ekstrak frames dari video untuk dijadikan dataset.
    
    Args:
        video_path: Path ke file video
        output_dir: Folder output untuk menyimpan frames
        frame_interval: Ambil 1 frame setiap N frames (default: 30 = 1 frame/detik untuk 30fps video)
        max_frames: Maksimal jumlah frames yang diambil (None = semua)
    """
    # Buat folder output jika belum ada
    os.makedirs(output_dir, exist_ok=True)
    
    # Buka video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Tidak bisa membuka video {video_path}")
        return
    
    # Info video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"Video Info:")
    print(f"  - Total frames: {total_frames}")
    print(f"  - FPS: {fps}")
    print(f"  - Durasi: {total_frames/fps:.2f} detik")
    print(f"  - Frame interval: {frame_interval} (mengambil 1 frame setiap {frame_interval} frames)")
    
    frame_count = 0
    saved_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Ambil frame sesuai interval
        if frame_count % frame_interval == 0:
            # Nama file: frame_0001.jpg, frame_0002.jpg, dst
            filename = f"frame_{saved_count:04d}.jpg"
            filepath = os.path.join(output_dir, filename)
            
            # Simpan frame
            cv2.imwrite(filepath, frame)
            saved_count += 1
            
            if saved_count % 10 == 0:
                print(f"Tersimpan: {saved_count} frames...")
            
            # Cek maksimal frames
            if max_frames and saved_count >= max_frames:
                print(f"Mencapai batas maksimal {max_frames} frames.")
                break
        
        frame_count += 1
    
    cap.release()
    print(f"\n✓ Selesai! Total {saved_count} frames tersimpan di: {output_dir}")
    print(f"\nLangkah selanjutnya:")
    print(f"1. Buka folder: {output_dir}")
    print(f"2. Annotasi setiap gambar menggunakan LabelImg atau Roboflow")
    print(f"3. Simpan label file (.txt) di folder labels yang sesuai")
    print(f"4. Split dataset menjadi train (80%) dan val (20%)")

def split_dataset(images_dir, labels_dir, train_ratio=0.8):
    """
    Split dataset menjadi train dan validation set.
    
    Args:
        images_dir: Folder berisi semua images
        labels_dir: Folder berisi semua labels
        train_ratio: Rasio untuk training set (default: 0.8 = 80%)
    """
    import random
    import shutil
    
    # Dapatkan daftar file images
    image_files = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    # Shuffle secara random
    random.shuffle(image_files)
    
    # Hitung split point
    train_count = int(len(image_files) * train_ratio)
    
    train_images = image_files[:train_count]
    val_images = image_files[train_count:]
    
    # Path untuk train dan val
    base_dir = os.path.dirname(images_dir)
    train_img_dir = os.path.join(base_dir, 'images', 'train')
    val_img_dir = os.path.join(base_dir, 'images', 'val')
    train_lbl_dir = os.path.join(base_dir, 'labels', 'train')
    val_lbl_dir = os.path.join(base_dir, 'labels', 'val')
    
    # Buat folder jika belum ada
    for dir_path in [train_img_dir, val_img_dir, train_lbl_dir, val_lbl_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Copy files ke folder train
    print(f"Memindahkan {len(train_images)} images ke training set...")
    for img_file in train_images:
        # Copy image
        src_img = os.path.join(images_dir, img_file)
        dst_img = os.path.join(train_img_dir, img_file)
        shutil.copy2(src_img, dst_img)
        
        # Copy label (jika ada)
        label_file = os.path.splitext(img_file)[0] + '.txt'
        src_lbl = os.path.join(labels_dir, label_file)
        dst_lbl = os.path.join(train_lbl_dir, label_file)
        if os.path.exists(src_lbl):
            shutil.copy2(src_lbl, dst_lbl)
    
    # Copy files ke folder val
    print(f"Memindahkan {len(val_images)} images ke validation set...")
    for img_file in val_images:
        # Copy image
        src_img = os.path.join(images_dir, img_file)
        dst_img = os.path.join(val_img_dir, img_file)
        shutil.copy2(src_img, dst_img)
        
        # Copy label (jika ada)
        label_file = os.path.splitext(img_file)[0] + '.txt'
        src_lbl = os.path.join(labels_dir, label_file)
        dst_lbl = os.path.join(val_lbl_dir, label_file)
        if os.path.exists(src_lbl):
            shutil.copy2(src_lbl, dst_lbl)
    
    print(f"\n✓ Dataset berhasil di-split:")
    print(f"  - Training: {len(train_images)} images ({train_ratio*100:.0f}%)")
    print(f"  - Validation: {len(val_images)} images ({(1-train_ratio)*100:.0f}%)")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract frames dari video untuk dataset')
    parser.add_argument('--video', type=str, required=True, help='Path ke file video')
    parser.add_argument('--output', type=str, default='dataset/raw_images', help='Folder output')
    parser.add_argument('--interval', type=int, default=30, help='Frame interval (ambil 1 frame setiap N frames)')
    parser.add_argument('--max_frames', type=int, default=None, help='Maksimal frames yang diambil')
    
    args = parser.parse_args()
    
    extract_frames(
        video_path=args.video,
        output_dir=args.output,
        frame_interval=args.interval,
        max_frames=args.max_frames
    )
