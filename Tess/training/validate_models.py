"""Bandingkan performa model sebelum dan sesudah update pada dataset yang sama.

- Model sebelum update: misalnya YOLO base (pretrained)
- Model sesudah update: model hasil fine-tune (best.pt) terbaru
"""

from .train_model import evaluate_model
import argparse
from pathlib import Path


def _collect_trained_models(
    runs_dir: str = "training/runs",
    experiment_prefix: str = "person_detection",
) -> list[Path]:
    """Kumpulkan semua path best.pt, diurutkan berdasarkan waktu (lama -> terbaru)."""

    root = Path(runs_dir)
    if not root.exists():
        return []

    candidates: list[Path] = []
    for exp_dir in root.glob(f"{experiment_prefix}*"):
        weights_path = exp_dir / "weights" / "best.pt"
        if weights_path.exists():
            candidates.append(weights_path)

    candidates.sort(key=lambda p: p.stat().st_mtime)
    return candidates


def get_latest_trained_model(
    runs_dir: str = "training/runs",
    experiment_prefix: str = "person_detection",
) -> str | None:
    """Ambil best.pt terbaru dari hasil training (model paling baru)."""

    candidates = _collect_trained_models(runs_dir=runs_dir, experiment_prefix=experiment_prefix)
    if not candidates:
        return None
    return str(candidates[-1])


def compare_models(base_model: str, new_model: str, dataset_yaml: str) -> None:
    """Evaluasi dua model pada dataset yang sama dan tampilkan hasil side-by-side."""
    print("\n" + "=" * 60)
    print("EVALUASI MODEL SEBELUM UPDATE")
    print("=" * 60)
    base_metrics = evaluate_model(base_model, dataset_yaml)

    print("\n" + "=" * 60)
    print("EVALUASI MODEL SESUDAH UPDATE")
    print("=" * 60)
    new_metrics = evaluate_model(new_model, dataset_yaml)

    # Ringkasan perbandingan singkat
    print("\n" + "=" * 60)
    print("RINGKASAN PERBANDINGAN")
    print("=" * 60)
    print(f"Dataset        : {dataset_yaml}")
    print(f"Base model     : {base_model}")
    print(f"Updated model  : {new_model}\n")

    print("Metric        | Sebelum | Sesudah")
    print("-------------|---------|--------")
    print(f"mAP50         | {base_metrics.box.map50:.4f} | {new_metrics.box.map50:.4f}")
    print(f"mAP50-95      | {base_metrics.box.map:.4f}  | {new_metrics.box.map:.4f}")
    print(f"Precision     | {base_metrics.box.mp:.4f}  | {new_metrics.box.mp:.4f}")
    print(f"Recall        | {base_metrics.box.mr:.4f}  | {new_metrics.box.mr:.4f}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bandingkan model sebelum & sesudah update")
    parser.add_argument(
        "--data",
        type=str,
        default="dataset/dataset.yaml",
        help="Path ke dataset YAML config",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="auto_prev",
        help=(
            "Model sebelum update. Gunakan 'auto_prev' (default) untuk "
            "otomatis memilih model best.pt SEBELUM yang terbaru di training/runs; "
            "jika hanya ada 1 model, akan dibandingkan dengan training/models/yolov8n.pt"
        ),
    )
    parser.add_argument(
        "--new_model",
        type=str,
        default="auto",
        help=(
            "Model sesudah update (mis. hasil fine-tune). "
            "Gunakan 'auto' untuk otomatis memilih best.pt terbaru di training/runs"
        ),
    )

    args = parser.parse_args()

    base_model_path = args.base_model
    new_model_path = args.new_model

    # Mode otomatis penuh: bandingkan model sebelumnya vs model terbaru
    if args.base_model == "auto_prev" and args.new_model == "auto":
        from typing import cast

        from_paths = _collect_trained_models(runs_dir="training/runs", experiment_prefix="person_detection")
        if not from_paths:
            raise FileNotFoundError(
                "Tidak ditemukan model best.pt di training/runs. "
                "Pastikan Anda sudah menjalankan training terlebih dahulu."
            )

        if len(from_paths) == 1:
            # Hanya ada 1 model hasil training → bandingkan dengan YOLO base
            latest = from_paths[-1]
            print("Hanya ditemukan 1 model hasil training.")
            print("Base model akan menggunakan training/models/yolov8n.pt")
            print(f"Model terbaru       : {latest}")
            base_model_path = "training/models/yolov8n.pt"
            new_model_path = str(latest)
        else:
            prev_model = from_paths[-2]
            latest = from_paths[-1]
            print("Menggunakan model sebelumnya dan terbaru:")
            print(f"Base model (sebelum): {prev_model}")
            print(f"Updated model       : {latest}")
            base_model_path = str(prev_model)
            new_model_path = str(latest)

    else:
        # Hanya new_model yang auto: gunakan model terbaru untuk new_model
        if args.new_model == "auto":
            latest = get_latest_trained_model(runs_dir="training/runs", experiment_prefix="person_detection")
            if latest is None:
                raise FileNotFoundError(
                    "Tidak ditemukan model best.pt di training/runs. "
                    "Pastikan Anda sudah menjalankan training terlebih dahulu."
                )
            print(f"Menggunakan model terbaru: {latest}")
            new_model_path = latest

        # Jika user masih isi 'auto_prev' tapi new_model bukan 'auto', itu ambiguous → tolak
        if args.base_model == "auto_prev" and args.new_model != "auto":
            raise ValueError(
                "Gunakan --base_model path_eksplisit atau biarkan default 'auto_prev' "
                "BERSAMA dengan --new_model auto (default) untuk mode otomatis penuh."
            )

    compare_models(
        base_model=base_model_path,
        new_model=new_model_path,
        dataset_yaml=args.data,
    )
