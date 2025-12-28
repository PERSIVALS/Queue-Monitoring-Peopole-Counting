"""
Script untuk testing model hasil training.
Test model pada gambar, video, atau webcam untuk melihat performa.
"""

from ultralytics import YOLO
import cv2
import os

def test_on_image(model_path, image_path, conf_threshold=0.5, save_result=True):
    """
    Test model pada single image.
    
    Args:
        model_path: Path ke model yang akan ditest
        image_path: Path ke image
        conf_threshold: Confidence threshold untuk deteksi
        save_result: Simpan hasil deteksi
    """
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    print(f"Mendeteksi objek pada: {image_path}")
    
    # Prediksi
    results = model(image_path, conf=conf_threshold)
    
    # Tampilkan hasil
    for r in results:
        img = r.plot()  # Plot bounding boxes
        cv2.imshow("Detection Result", img)
        
        # Simpan hasil
        if save_result:
            output_path = image_path.replace('.', '_detected.')
            cv2.imwrite(output_path, img)
            print(f"Hasil disimpan di: {output_path}")
        
        # Info deteksi
        num_detections = len(r.boxes)
        print(f"Terdeteksi: {num_detections} objek")
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def test_on_video(model_path, video_source=0, conf_threshold=0.5, save_result=False):
    """
    Test model pada video atau webcam secara real-time.
    
    Args:
        model_path: Path ke model
        video_source: 0 untuk webcam, atau path ke file video
        conf_threshold: Confidence threshold
        save_result: Simpan hasil video (warning: file besar!)
    """
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Buka video
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        print(f"Error: Tidak bisa membuka video source {video_source}")
        return
    
    # Setup video writer jika ingin save
    writer = None
    if save_result and isinstance(video_source, str):
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        output_path = video_source.replace('.', '_detected.')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Video akan disimpan di: {output_path}")
    
    print("Tekan 'q' untuk keluar")
    
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Prediksi pada frame
        results = model(frame, conf=conf_threshold, verbose=False)
        
        # Plot hasil
        annotated_frame = results[0].plot()
        
        # Tambahkan info
        num_detections = len(results[0].boxes)
        cv2.putText(annotated_frame, f"Detected: {num_detections} person(s)", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Frame: {frame_count}", 
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Tampilkan
        cv2.imshow("Model Testing", annotated_frame)
        
        # Simpan jika diminta
        if writer:
            writer.write(annotated_frame)
        
        frame_count += 1
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    
    print(f"\nTotal frames diproses: {frame_count}")

def compare_models(model_paths, test_image, conf_threshold=0.5):
    """
    Bandingkan beberapa model pada image yang sama.
    
    Args:
        model_paths: List path ke models
        test_image: Path ke test image
        conf_threshold: Confidence threshold
    """
    import matplotlib.pyplot as plt
    
    num_models = len(model_paths)
    fig, axes = plt.subplots(1, num_models, figsize=(6*num_models, 6))
    
    if num_models == 1:
        axes = [axes]
    
    for idx, model_path in enumerate(model_paths):
        print(f"\nTesting model: {model_path}")
        model = YOLO(model_path)
        
        # Prediksi
        results = model(test_image, conf=conf_threshold)
        img = results[0].plot()
        
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Plot
        axes[idx].imshow(img_rgb)
        axes[idx].set_title(f"{os.path.basename(model_path)}\nDetections: {len(results[0].boxes)}")
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\nPerbandingan disimpan di: model_comparison.png")
    plt.show()

def benchmark_model(model_path, test_images_dir, conf_threshold=0.5):
    """
    Benchmark model pada banyak images untuk mendapat statistik performa.
    
    Args:
        model_path: Path ke model
        test_images_dir: Folder berisi test images
        conf_threshold: Confidence threshold
    """
    import time
    import glob
    
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Dapatkan semua images
    image_files = glob.glob(os.path.join(test_images_dir, "*.jpg")) + \
                  glob.glob(os.path.join(test_images_dir, "*.png"))
    
    if not image_files:
        print(f"Tidak ada image di folder: {test_images_dir}")
        return
    
    print(f"Testing pada {len(image_files)} images...")
    
    inference_times = []
    detection_counts = []
    
    for img_path in image_files:
        start_time = time.time()
        results = model(img_path, conf=conf_threshold, verbose=False)
        inference_time = time.time() - start_time
        
        inference_times.append(inference_time)
        detection_counts.append(len(results[0].boxes))
    
    # Statistik
    avg_time = sum(inference_times) / len(inference_times)
    avg_detections = sum(detection_counts) / len(detection_counts)
    fps = 1 / avg_time
    
    print(f"\n{'='*60}")
    print(f"BENCHMARK RESULTS")
    print(f"{'='*60}")
    print(f"Total images        : {len(image_files)}")
    print(f"Avg inference time  : {avg_time*1000:.2f} ms")
    print(f"Avg FPS             : {fps:.2f}")
    print(f"Avg detections      : {avg_detections:.2f}")
    print(f"Min inference time  : {min(inference_times)*1000:.2f} ms")
    print(f"Max inference time  : {max(inference_times)*1000:.2f} ms")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Test trained YOLOv8 model')
    parser.add_argument('--model', type=str, required=True, 
                        help='Path ke trained model (.pt file)')
    parser.add_argument('--mode', type=str, default='video', 
                        choices=['image', 'video', 'webcam', 'compare', 'benchmark'],
                        help='Test mode')
    parser.add_argument('--source', type=str, default='0',
                        help='Source: image path, video path, atau 0 untuk webcam')
    parser.add_argument('--conf', type=float, default=0.5,
                        help='Confidence threshold')
    parser.add_argument('--save', action='store_true',
                        help='Simpan hasil deteksi')
    parser.add_argument('--compare', type=str, nargs='+',
                        help='List model paths untuk comparison')
    parser.add_argument('--benchmark_dir', type=str,
                        help='Folder berisi test images untuk benchmark')
    
    args = parser.parse_args()
    
    if args.mode == 'image':
        test_on_image(args.model, args.source, args.conf, args.save)
    
    elif args.mode == 'video':
        test_on_video(args.model, args.source, args.conf, args.save)
    
    elif args.mode == 'webcam':
        test_on_video(args.model, 0, args.conf, False)
    
    elif args.mode == 'compare':
        if not args.compare:
            print("Error: --compare memerlukan list model paths")
        else:
            compare_models(args.compare, args.source, args.conf)
    
    elif args.mode == 'benchmark':
        if not args.benchmark_dir:
            print("Error: --benchmark_dir diperlukan untuk mode benchmark")
        else:
            benchmark_model(args.model, args.benchmark_dir, args.conf)
