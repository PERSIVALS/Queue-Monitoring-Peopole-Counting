"""
Script untuk melatih model YOLOv8 dengan custom dataset.
Training akan menggunakan transfer learning dari model pre-trained.
"""

from ultralytics import YOLO
import os
import torch

def train_model(
    dataset_yaml='../dataset/dataset.yaml',
    base_model='../models/yolov8n.pt',
    epochs=50,
    batch_size=8,
    img_size=640,
    project='training/runs',
    name='person_detection',
    device='cpu'  # '0' untuk GPU, 'cpu' untuk CPU
):
    """
    Melatih model YOLOv8 dengan custom dataset.
    
    Args:
        dataset_yaml: Path ke file konfigurasi dataset
        base_model: Model dasar untuk transfer learning
        epochs: Jumlah epoch training
        batch_size: Ukuran batch
        img_size: Ukuran input image
        project: Folder untuk menyimpan hasil training
        name: Nama eksperimen
        device: Device untuk training ('0' = GPU 0, 'cpu' = CPU)
    """
    
    # Cek ketersediaan GPU
    if device == '0' and not torch.cuda.is_available():
        print("⚠️  GPU tidak tersedia, menggunakan CPU...")
        device = 'cpu'
    else:
        print(f"✓ Menggunakan device: {device}")
    
    # Load model dasar
    print(f"\nMemuat model dasar: {base_model}")
    model = YOLO(base_model)
    
    # Informasi training
    print(f"\n{'='*60}")
    print(f"KONFIGURASI TRAINING")
    print(f"{'='*60}")
    print(f"Dataset config    : {dataset_yaml}")
    print(f"Base model        : {base_model}")
    print(f"Epochs            : {epochs}")
    print(f"Batch size        : {batch_size}")
    print(f"Image size        : {img_size}")
    print(f"Device            : {device}")
    print(f"Output folder     : {project}/{name}")
    print(f"{'='*60}\n")
    
    # Mulai training
    print("🚀 Memulai training...\n")
    
    results = model.train(
        data=dataset_yaml,      # Path ke dataset config
        epochs=epochs,          # Jumlah epoch
        batch=batch_size,       # Batch size
        imgsz=img_size,         # Ukuran image
        project=project,        # Folder output
        name=name,              # Nama experiment
        device=device,          # Device (GPU/CPU)
        
        # Hyperparameters (bisa disesuaikan)
        patience=10,            # Early stopping patience
        save=True,              # Simpan checkpoint
        save_period=5,          # Simpaban setiap N epoch
        
        # Augmentasi data
        augment=True,
        hsv_h=0.015,           # Hue augmentation
        hsv_s=0.7,             # Saturation augmentation
        hsv_v=0.4,             # Value augmentation
        degrees=0.5,           # Rotation
        translate=0.05,         # Translation
        scale=0.3,             # Scale
        fliplr=0.5,            # Horizontal flip probability
        
        # Optimizer
        optimizer='SGD',       # SGD, Adam, AdamW
        lr0=0.01,              # Initial learning rate
        momentum=0.937,
        weight_decay=0.0005,
        
        # Validation
        val=True,              # Validate during training
        plots=True,            # Simpan plot training
        
        # Resume training (jika ingin melanjutkan training sebelumnya)
        # resume=True,         # Uncomment untuk resume dari last.pt
    )
    
    print(f"\n{'='*60}")
    print(f"✓ TRAINING SELESAI!")
    print(f"{'='*60}")
    print(f"Model terbaik disimpan di: {project}/{name}/weights/best.pt")
    print(f"Model terakhir disimpan di: {project}/{name}/weights/last.pt")
    print(f"Plot dan metrics: {project}/{name}/")
    
    return results

def evaluate_model(model_path, dataset_yaml='../dataset/dataset.yaml'):
    """
    Evaluasi model pada validation set.
    
    Args:
        model_path: Path ke model yang akan dievaluasi
        dataset_yaml: Path ke dataset config
    """
    print(f"\nMengevaluasi model: {model_path}")
    
    model = YOLO(model_path)
    
    # Validasi
    metrics = model.val(data=dataset_yaml)
    
    print(f"\n{'='*60}")
    print(f"HASIL EVALUASI")
    print(f"{'='*60}")
    print(f"mAP50     : {metrics.box.map50:.4f}")
    print(f"mAP50-95  : {metrics.box.map:.4f}")
    print(f"Precision : {metrics.box.mp:.4f}")
    print(f"Recall    : {metrics.box.mr:.4f}")
    print(f"{'='*60}\n")
    
    return metrics

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Training YOLOv8 dengan custom dataset')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval'], 
                        help='Mode: train atau eval')
    parser.add_argument('--data', type=str, default='../dataset/dataset.yaml', 
                        help='Path ke dataset YAML config')
    parser.add_argument('--model', type=str, default='../models/yolov8n.pt', 
                        help='Path ke base model (untuk train) atau trained model (untuk eval)')
    parser.add_argument('--epochs', type=int, default=50, 
                        help='Jumlah epoch training')
    parser.add_argument('--batch', type=int, default=16, 
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640, 
                        help='Ukuran input image')
    parser.add_argument('--device', type=str, default='0', 
                        help='Device: 0 untuk GPU, cpu untuk CPU')
    parser.add_argument('--name', type=str, default='person_detection', 
                        help='Nama experiment')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        # Training mode
        train_model(
            dataset_yaml=args.data,
            base_model=args.model,
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.imgsz,
            device=args.device,
            name=args.name
        )
    
    elif args.mode == 'eval':
        # Evaluation mode
        evaluate_model(
            model_path=args.model,
            dataset_yaml=args.data
        )
