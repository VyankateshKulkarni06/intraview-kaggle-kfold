import os
import sys
import time
import json
import yaml
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.model_factory import create_model
from src.datasets.dental_dataset import DentalDataset
from src.datasets.data_utils import get_transforms
from src.utils.metrics import compute_metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark latency, peak memory, and export predictions.json from a trained .pth checkpoint."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to model YAML config (e.g., src/configs/mobilenetv3_small.yaml)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained .pth file (e.g., best_model.pth)")
    parser.add_argument("--test-dir", type=str, default=None, help="Optional path to clean test directory (e.g., data/processed_test)")
    parser.add_argument("--output-dir", type=str, default="outputs/benchmarks", help="Where to save benchmark JSON and predictions.json")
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
    peak_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None
    return {
        "batch_size": batch_size,
        "mean_latency_ms": round(float(np.mean(arr)), 3),
        "median_latency_ms": round(float(np.median(arr)), 3),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
        "throughput_img_s": round(float(batch_size * 1000.0 / np.mean(arr)), 2),
        "peak_memory_mb": round(float(peak_mem), 2) if peak_mem is not None else None,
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
    results = {
        "model_name": model_cfg["name"],
        "checkpoint": args.checkpoint,
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "batch_1": measure_latency(model, input_size, 1, device),
        "batch_32": measure_latency(model, input_size, 32, device),
    }

    if args.test_dir and os.path.isdir(args.test_dir):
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
        results["test_metrics"] = compute_metrics(y_true, y_pred)

        pred_path = os.path.join(args.output_dir, f"{model_cfg['name']}_predictions.json")
        with open(pred_path, "w", encoding="utf-8") as f:
            json.dump(
                [
                    {
                        "image_path": test_ds.all_samples[i][0],
                        "true_label": int(y_true[i]),
                        "pred_label": int(y_pred[i]),
                        "probs": [round(float(p), 6) for p in y_probs[i]],
                    }
                    for i in range(len(y_true))
                ],
                f,
                indent=2,
            )
        print(f"[BENCHMARK] Saved predictions to: {pred_path}")

    out_json = os.path.join(args.output_dir, f"{model_cfg['name']}_benchmark.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

