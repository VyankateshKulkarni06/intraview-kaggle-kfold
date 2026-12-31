import os
import sys
import csv
import time
import json
import yaml
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    cohen_kappa_score,
    matthews_corrcoef,
    log_loss,
)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.model_factory import create_model
from src.datasets.dental_dataset import DentalDataset
from src.datasets.data_utils import get_transforms


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark an existing trained .pth checkpoint independently (never used in K-Fold CV)."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to model YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to existing .pth checkpoint.")
    parser.add_argument("--test-dir", type=str, default=None, help="Path to clean hold-out test directory.")
    parser.add_argument("--output-dir", type=str, default="outputs/benchmarks", help="Output directory.")
    return parser.parse_args()


@torch.no_grad()
def measure_latency(model: torch.nn.Module, input_size: int, batch_size: int, device: torch.device, warmup: int = 20, iters: int = 100):
    model.eval()
    dummy = torch.randn(batch_size, 3, input_size, input_size, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    for _ in range(warmup):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms)
    peak_mem = round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2) if device.type == "cuda" else None
    return {
        "batch_size": batch_size,
        "mean_latency_ms": round(float(np.mean(arr)), 3),
        "median_latency_ms": round(float(np.median(arr)), 3),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
        "throughput_img_s": round(float(batch_size * 1000.0 / np.mean(arr)), 2),
        "peak_memory_mb": peak_mem,
    }


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_cfg = config["model"]
    input_size = config["data"].get("input_size", 224)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = create_model(
        model_name=model_cfg["name"],
        pretrained=False,
        num_classes=model_cfg.get("num_classes", 8),
        img_size=input_size,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    total_params = sum(p.numel() for p in model.parameters())
    model_size_mb = round(os.path.getsize(args.checkpoint) / (1024 ** 2), 3)

    inf_results = {
        "label": "existing_holdout_checkpoint_benchmark",
        "model_name": model_cfg["name"],
        "checkpoint": args.checkpoint,
        "device_type": device.type,
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_params": int(total_params),
        "checkpoint_file_size_mb": model_size_mb,
        "batch_1": measure_latency(model, input_size, 1, device),
        "batch_32": measure_latency(model, input_size, 32, device),
    }
    with open(os.path.join(args.output_dir, "inference_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(inf_results, f, indent=2)

    if args.test_dir and os.path.isdir(args.test_dir):
        classes = DentalDataset.CLASSES
        test_ds = DentalDataset(data_dir=args.test_dir, split="all", transform=get_transforms(input_size, is_train=False))
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)
        all_true, all_pred, all_probs = [], [], []
        with torch.no_grad():
            for images, labels in test_loader:
                outputs = model(images.to(device))
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                all_true.append(labels.numpy())
                all_pred.append(outputs.argmax(dim=1).cpu().numpy())
                all_probs.append(probs)

        y_true = np.concatenate(all_true)
        y_pred = np.concatenate(all_pred)
        y_probs = np.concatenate(all_probs)

        raw_cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
        cls_report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, zero_division=0)

        metrics = {
            "label": "existing_holdout_checkpoint_benchmark",
            "model_name": model_cfg["name"],
            "num_samples": int(len(y_true)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
            "mcc": float(matthews_corrcoef(y_true, y_pred)),
            "cross_entropy_loss": float(log_loss(y_true, y_probs, labels=list(range(len(classes))))),
            "confusion_matrix": raw_cm.tolist(),
            "per_class_report": cls_report,
        }
        with open(os.path.join(args.output_dir, "existing_checkpoint_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        with open(os.path.join(args.output_dir, "predictions.json"), "w", encoding="utf-8") as f:
            json.dump(
                [
                    {
                        "image_path": test_ds.all_samples[i][0],
                        "true_label": int(y_true[i]),
                        "pred_label": int(y_pred[i]),
                        "correct": bool(y_true[i] == y_pred[i]),
                        "probs": [round(float(p), 6) for p in y_probs[i]],
                    }
                    for i in range(len(y_true))
                ],
                f,
                indent=2,
            )

        with open(os.path.join(args.output_dir, "confusion_matrix.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["true\\pred"] + classes)
            for i, cls in enumerate(classes):
                writer.writerow([cls] + [int(v) for v in raw_cm[i]])

        print(f"[BENCHMARK] Existing checkpoint Acc={metrics['accuracy']*100:.2f}% | MacroF1={metrics['f1_macro']*100:.2f}%")
    print(json.dumps(inf_results, indent=2))


if __name__ == "__main__":
    main()
