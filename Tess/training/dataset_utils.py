"""
Helper utilities untuk data augmentation dan dataset preparation.
"""

import cv2
import os
import random
import albumentations as A
from pathlib import Path

class DataAugmentor:
    """
    Class untuk melakukan augmentasi data pada dataset images.
    Berguna untuk memperbanyak variasi dataset.
    """
    
    def __init__(self):
        # Definisi augmentation pipeline
        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.GaussNoise(p=0.2),
            A.Blur(blur_limit=3, p=0.2),
            A.RandomGamma(p=0.3),
            A.HueSaturationValue(p=0.3),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    def augment_image(self, image_path, label_path, output_dir, num_augments=3):
        """
        Augmentasi single image beserta label-nya.
        
        Args:
            image_path: Path ke image
            label_path: Path ke label file (.txt)
            output_dir: Folder output
            num_augments: Jumlah augmented images yang dihasilkan
        """
        # Baca image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Tidak bisa membaca {image_path}")
            return
        
        height, width = image.shape[:2]
        
        # Baca labels
        bboxes = []
        class_labels = []
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls = int(parts[0])
                        x_center, y_center, w, h = map(float, parts[1:5])
                        bboxes.append([x_center, y_center, w, h])
                        class_labels.append(cls)
        
        # Generate augmented versions
        base_name = Path(image_path).stem
        ext = Path(image_path).suffix
        
        for i in range(num_augments):
            try:
                # Apply augmentation
                transformed = self.transform(
                    image=image,
                    bboxes=bboxes,
                    class_labels=class_labels
                )
                
                aug_image = transformed['image']
                aug_bboxes = transformed['bboxes']
                aug_labels = transformed['class_labels']
                
                # Simpan augmented image
                aug_image_name = f"{base_name}_aug{i}{ext}"
                aug_image_path = os.path.join(output_dir, 'images', aug_image_name)
                cv2.imwrite(aug_image_path, aug_image)
                
                # Simpan augmented label
                aug_label_name = f"{base_name}_aug{i}.txt"
                aug_label_path = os.path.join(output_dir, 'labels', aug_label_name)
                
                with open(aug_label_path, 'w') as f:
                    for bbox, cls in zip(aug_bboxes, aug_labels):
                        x_center, y_center, w, h = bbox
                        f.write(f"{cls} {x_center} {y_center} {w} {h}\n")
                
                print(f"✓ Generated: {aug_image_name}")
                
            except Exception as e:
                print(f"Error augmenting {image_path}: {e}")

def check_dataset_integrity(dataset_dir):
    """
    Cek integritas dataset (pastikan setiap image punya label file).
    
    Args:
        dataset_dir: Path ke dataset root
    """
    print(f"Checking dataset integrity: {dataset_dir}\n")
    
    for split in ['train', 'val']:
        images_dir = os.path.join(dataset_dir, 'images', split)
        labels_dir = os.path.join(dataset_dir, 'labels', split)
        
        if not os.path.exists(images_dir):
            print(f"⚠️  Folder tidak ditemukan: {images_dir}")
            continue
        
        # Dapatkan semua images
        image_files = [f for f in os.listdir(images_dir) 
                      if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        missing_labels = []
        empty_labels = []
        valid_count = 0
        
        for img_file in image_files:
            label_file = os.path.splitext(img_file)[0] + '.txt'
            label_path = os.path.join(labels_dir, label_file)
            
            if not os.path.exists(label_path):
                missing_labels.append(img_file)
            else:
                # Cek apakah label kosong
                with open(label_path, 'r') as f:
                    content = f.read().strip()
                    if not content:
                        empty_labels.append(img_file)
                    else:
                        valid_count += 1
        
        # Report
        print(f"{'='*60}")
        print(f"SPLIT: {split.upper()}")
        print(f"{'='*60}")
        print(f"Total images     : {len(image_files)}")
        print(f"Valid pairs      : {valid_count}")
        print(f"Missing labels   : {len(missing_labels)}")
        print(f"Empty labels     : {len(empty_labels)}")
        
        if missing_labels:
            print(f"\n⚠️  Images tanpa label:")
            for img in missing_labels[:5]:  # Show first 5
                print(f"   - {img}")
            if len(missing_labels) > 5:
                print(f"   ... dan {len(missing_labels) - 5} lainnya")
        
        if empty_labels:
            print(f"\n⚠️  Label files kosong:")
            for img in empty_labels[:5]:
                print(f"   - {img}")
            if len(empty_labels) > 5:
                print(f"   ... dan {len(empty_labels) - 5} lainnya")
        
        print()

def visualize_dataset_samples(dataset_dir, split='train', num_samples=5):
    """
    Visualisasi beberapa sample dari dataset untuk verifikasi.
    
    Args:
        dataset_dir: Path ke dataset root
        split: 'train' atau 'val'
        num_samples: Jumlah samples yang ditampilkan
    """
    import matplotlib.pyplot as plt
    
    images_dir = os.path.join(dataset_dir, 'images', split)
    labels_dir = os.path.join(dataset_dir, 'labels', split)
    
    # Ambil random samples
    image_files = [f for f in os.listdir(images_dir) 
                  if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    if not image_files:
        print(f"Tidak ada images di {images_dir}")
        return
    
    samples = random.sample(image_files, min(num_samples, len(image_files)))
    
    fig, axes = plt.subplots(1, len(samples), figsize=(5*len(samples), 5))
    if len(samples) == 1:
        axes = [axes]
    
    for idx, img_file in enumerate(samples):
        # Baca image
        img_path = os.path.join(images_dir, img_file)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        height, width = img.shape[:2]
        
        # Baca label
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(labels_dir, label_file)
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls, x_c, y_c, w, h = map(float, parts[:5])
                        
                        # Convert YOLO format ke pixel coordinates
                        x1 = int((x_c - w/2) * width)
                        y1 = int((y_c - h/2) * height)
                        x2 = int((x_c + w/2) * width)
                        y2 = int((y_c + h/2) * height)
                        
                        # Draw bbox
                        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(img, f"person", (x1, y1-10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        axes[idx].imshow(img)
        axes[idx].set_title(img_file)
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_samples.png', dpi=150, bbox_inches='tight')
    print(f"Visualisasi disimpan di: dataset_samples.png")
    plt.show()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Dataset utilities')
    parser.add_argument('--action', type=str, required=True,
                        choices=['check', 'visualize', 'augment'],
                        help='Action to perform')
    parser.add_argument('--dataset_dir', type=str, default='dataset',
                        help='Path ke dataset directory')
    parser.add_argument('--split', type=str, default='train',
                        choices=['train', 'val'],
                        help='Dataset split')
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of samples untuk visualize')
    
    args = parser.parse_args()
    
    if args.action == 'check':
        check_dataset_integrity(args.dataset_dir)
    
    elif args.action == 'visualize':
        visualize_dataset_samples(args.dataset_dir, args.split, args.num_samples)
    
    elif args.action == 'augment':
        print("Augmentation feature: To be implemented with specific image/label paths")
