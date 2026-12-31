import os
import sys
import time
import yaml
import json
import hashlib
import argparse
import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Any, Tuple
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report

# Add project root to python path for seamless imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.seed import set_seed
from src.utils.logger import ExperimentLogger
from src.datasets.data_utils import get_transforms
from src.datasets.dental_dataset import DentalDataset
from src.models.model_factory import create_model
from src.training.trainer import Trainer


def parse_kfold_args():
    parser = argparse.ArgumentParser(
        description="Leakage-Free Stratified K-Fold Cross-Validation Engine for Intraoral Dental Classification."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the model YAML configuration file (e.g., src/configs/mobilenetv3_small.yaml)"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--k",
        type=int,
        help="Single number of folds (K >= 2, e.g., 5, 7, 9, 10)."
    )
    group.add_argument(
        "--ks",
        type=int,
        nargs="+",
        help="List of fold counts to sweep in one run (e.g., --ks 2 3 5 7 9 10)."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Path to clean deduplicated dataset (default: data/processed). Must NOT be pre-augmented."
    )
    parser.add_argument(
        "--phase1-epochs",
        type=int,
        default=5,
        help="Head-only calibration epochs per fold (default: 5)."
    )
    parser.add_argument(
        "--phase2-epochs",
        type=int,
        default=15,
        help="Full fine-tuning epochs per fold (default: 15)."
    )
    parser.add_argument(
        "--drive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Redirect checkpoints and outputs to Google Drive when running on Colab (default: True)."
    )
    args = parser.parse_args()
    ks = [args.k] if args.k is not None else args.ks
    if any(k < 2 for k in ks):
        raise ValueError(f"All K values must be >= 2, got: {ks}")
    args.ks = ks
    return args


class DentalSubsetWrapper(Dataset):
    """
    Subset wrapper applying distinct transforms per fold partition:
    - Training fold: online medical-safe augmentation (no flips).
    - Validation/test fold: deterministic resize + ImageNet normalization only.
    """

    def __init__(self, dataset: DentalDataset, indices: List[int], transform: Any):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        original_idx = self.indices[idx]
        image_path, label = self.dataset.all_samples[original_idx]

        from PIL import Image
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            augmented = self.transform(image=np.array(image))
            image_tensor = augmented["image"]
        else:
            image_tensor = torch.from_numpy(np.array(image).transpose(2, 0, 1)).float() / 255.0

        return image_tensor, label


@torch.no_grad()
def collect_fold_predictions(
    model: nn.Module,
    val_loader: DataLoader,
    dataset: DentalDataset,
    test_indices: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Collects sample-level predictions & probabilities for paired significance tests."""
    model.eval()
    all_true, all_pred, all_probs = [], [], []

    for images, labels in val_loader:
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(dim=1).cpu().numpy()

        all_true.append(labels.numpy())
        all_pred.append(preds)
        all_probs.append(probs)

    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    y_probs = np.concatenate(all_probs)

    records = []
    for i, orig_idx in enumerate(test_indices):
        img_path, _ = dataset.all_samples[int(orig_idx)]
        records.append({
            "image_path": img_path,
            "true_label": int(y_true[i]),
            "pred_label": int(y_pred[i]),
            "probs": [round(float(p), 6) for p in y_probs[i]],
        })

    return y_true, y_pred, records


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    input_size: int,
    device: torch.device,
    warmup: int = 20,
    iters: int = 100,
) -> Dict[str, Any]:
    """Measures batch=1 inference latency (ms) and peak GPU memory (MB)."""
    model.eval()
    dummy = torch.randn(1, 3, input_size, input_size, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    for _ in range(warmup):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    latencies_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else None
    )

    arr = np.array(latencies_ms)
    return {
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "batch_size": 1,
        "iterations": iters,
        "mean_latency_ms": round(float(np.mean(arr)), 3),
        "median_latency_ms": round(float(np.median(arr)), 3),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
        "throughput_img_s": round(float(1000.0 / np.mean(arr)), 2),
        "peak_memory_mb": round(float(peak_mem_mb), 2) if peak_mem_mb is not None else None,
    }


def run_single_k(
    config: Dict[str, Any],
    master_dataset: DentalDataset,
    k: int,
    output_root: str,
    phase1_epochs: int,
    phase2_epochs: int,
    device: torch.device,
):
    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["data"]
    paths_cfg = config["paths"]
    base_seed = train_cfg.get("seed", 42)
    input_size = data_cfg.get("input_size", 224)

    all_samples = master_dataset.all_samples
    paths = [s[0] for s in all_samples]
    labels = np.array([s[1] for s in all_samples])

    print(f"\n[KFOLD] Starting Stratified {k}-Fold CV on {len(all_samples)} clean images (per-fold online augmentation)...")
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=base_seed)

    train_transform = get_transforms(input_size=input_size, is_train=True)
    val_transform = get_transforms(input_size=input_size, is_train=False)

    fold_accuracies, fold_precisions, fold_recalls, fold_f1_scores = [], [], [], []
    oof_true, oof_pred = [], []
    inference_stats = None

    kfold_outputs_dir = os.path.join(output_root, "outputs", "kfold")
    os.makedirs(kfold_outputs_dir, exist_ok=True)

    for fold, (train_idx, test_idx) in enumerate(skf.split(paths, labels)):
        # Strict zero-leakage check
        assert len(set(train_idx) & set(test_idx)) == 0, f"Data leakage detected in fold {fold + 1}!"

        set_seed(base_seed + fold)
        print("\n" + "=" * 60)
        print(f"[KFOLD K={k}] FOLD {fold + 1}/{k} | Train: {len(train_idx)} (aug online) | Val: {len(test_idx)} (clean)")
        print("=" * 60)

        fold_name = f"kfold_{model_cfg['name']}_k{k}_fold{fold + 1}"
        log_dir = os.path.join(output_root, paths_cfg.get("log_dir", "logs"))
        logger = ExperimentLogger(log_dir=log_dir, experiment_name=fold_name, use_tensorboard=False)

        train_subset = DentalSubsetWrapper(master_dataset, train_idx.tolist(), train_transform)
        test_subset = DentalSubsetWrapper(master_dataset, test_idx.tolist(), val_transform)

        # Class-aware sampling & loss weights computed strictly from this fold's training set
        train_subset_labels = [labels[idx] for idx in train_idx]
        class_counts = np.bincount(train_subset_labels, minlength=len(DentalDataset.CLASSES))
        sample_weights = np.array([1.0 / class_counts[label] for label in train_subset_labels])
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=len(sample_weights),
            replacement=True,
        )

        batch_size = train_cfg.get("batch_size", 32)
        num_workers = data_cfg.get("num_workers", 2)

        train_loader = DataLoader(train_subset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)
        val_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

        model = create_model(
            model_name=model_cfg["name"],
            pretrained=model_cfg.get("pretrained", True),
            num_classes=model_cfg.get("num_classes", len(DentalDataset.CLASSES)),
            img_size=input_size,
        )

        loss_class_weights = (1.0 / torch.tensor(class_counts, dtype=torch.float32))
        loss_class_weights = (loss_class_weights / loss_class_weights.sum() * len(DentalDataset.CLASSES)).to(device)
        loss_fn = nn.CrossEntropyLoss(weight=loss_class_weights)

        fold_checkpoint_dir = os.path.join(
            output_root, paths_cfg.get("checkpoint_dir", "checkpoints"), "kfold", model_cfg["name"], f"k{k}_fold{fold + 1}"
        )

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_fn=loss_fn,
            logger=logger,
            device=device,
            checkpoint_dir=fold_checkpoint_dir,
            early_stopping_patience=train_cfg.get("early_stopping_patience", 7),
            grad_clip_norm=train_cfg.get("gradient_clip_max_norm", 1.0),
            amp=train_cfg.get("amp", True),
        )

        fold_log_file = os.path.join(log_dir, fold_name, "experiment.log")
        best_checkpoint = os.path.join(fold_checkpoint_dir, "best_model.pth")

        is_completed = False
        if os.path.exists(best_checkpoint) and os.path.exists(fold_log_file):
            with open(fold_log_file, "r", encoding="utf-8") as f:
                if f"[FOLD {fold + 1}] Completed!" in f.read():
                    is_completed = True

        if is_completed:
            print(f"[KFOLD] Fold {fold + 1} already completed. Resuming from {best_checkpoint}...")
            trainer.load_checkpoint(best_checkpoint)
        else:
            trainer.fit(
                phase1_epochs=phase1_epochs,
                phase2_epochs=phase2_epochs,
                phase1_lr=float(train_cfg.get("phase1_lr", 1e-3)),
                phase2_lr=float(train_cfg.get("phase2_lr", 1e-4)),
                weight_decay=float(train_cfg.get("weight_decay", 0.01)),
                warmup_epochs=3,
            )
            trainer.load_checkpoint(best_checkpoint)

        _, eval_metrics = trainer.validate()
        fold_accuracies.append(eval_metrics["Val_Accuracy"])
        fold_precisions.append(eval_metrics["Val_Precision_Macro"])
        fold_recalls.append(eval_metrics["Val_Recall_Macro"])
        fold_f1_scores.append(eval_metrics["Val_F1_Macro"])

        # Export sample-level predictions for paired statistical tests & OOF confusion matrix
        y_true_f, y_pred_f, pred_records = collect_fold_predictions(model, val_loader, master_dataset, test_idx, device)
        oof_true.append(y_true_f)
        oof_pred.append(y_pred_f)

        pred_path = os.path.join(kfold_outputs_dir, f"{model_cfg['name']}_k{k}_fold{fold + 1}_predictions.json")
        with open(pred_path, "w", encoding="utf-8") as f:
            json.dump(pred_records, f, indent=2)

        if fold == 0:
            inference_stats = benchmark_inference(model, input_size=input_size, device=device)

        logger.info(
            f"[FOLD {fold + 1}] Completed! Test Acc: {eval_metrics['Val_Accuracy']:.4f} | "
            f"Test Macro F1: {eval_metrics['Val_F1_Macro']:.4f}"
        )
        logger.close()

    # Aggregate OOF metrics across all K folds
    oof_y_true = np.concatenate(oof_true)
    oof_y_pred = np.concatenate(oof_pred)
    oof_cm = confusion_matrix(oof_y_true, oof_y_pred).tolist()
    oof_cls_report = classification_report(
        oof_y_true, oof_y_pred, target_names=DentalDataset.CLASSES, output_dict=True, zero_division=0
    )

    mean_acc, std_acc = float(np.mean(fold_accuracies)), float(np.std(fold_accuracies))
    mean_prec, std_prec = float(np.mean(fold_precisions)), float(np.std(fold_precisions))
    mean_rec, std_rec = float(np.mean(fold_recalls)), float(np.std(fold_recalls))
    mean_f1, std_f1 = float(np.mean(fold_f1_scores)), float(np.std(fold_f1_scores))

    print("\n" + "=" * 70)
    print(f"LEAKAGE-FREE STRATIFIED K-FOLD SUMMARY (K={k}) | {model_cfg['name'].upper()}")
    print("=" * 70)
    print(f"Accuracy  : {mean_acc * 100:.2f}% ± {std_acc * 100:.2f}%")
    print(f"Precision : {mean_prec * 100:.2f}% ± {std_prec * 100:.2f}%")
    print(f"Recall    : {mean_rec * 100:.2f}% ± {std_rec * 100:.2f}%")
    print(f"F1-Score  : {mean_f1 * 100:.2f}% ± {std_f1 * 100:.2f}%")
    if inference_stats:
        print(f"Inference : {inference_stats['mean_latency_ms']} ms/img | Peak Mem: {inference_stats['peak_memory_mb']} MB")
    print("=" * 70)

    kfold_report_path = os.path.join(kfold_outputs_dir, f"{model_cfg['name']}_k{k}_report.json")
    with open(kfold_report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": model_cfg["name"],
                "k": k,
                "augmentation_protocol": "per_fold_train_only_online_no_flips",
                "total_clean_images": len(all_samples),
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "mean_precision": mean_prec,
                "std_precision": std_prec,
                "mean_recall": mean_rec,
                "std_recall": std_rec,
                "mean_f1": mean_f1,
                "std_f1": std_f1,
                "fold_accuracies": fold_accuracies,
                "fold_f1s": fold_f1_scores,
                "oof_confusion_matrix": oof_cm,
                "oof_per_class_report": oof_cls_report,
                "inference_benchmark": inference_stats,
            },
            f,
            indent=4,
        )

    kfold_reports_root = os.path.join(output_root, "outputs", "reports")
    os.makedirs(kfold_reports_root, exist_ok=True)
    report_md_path = os.path.join(kfold_reports_root, "kfold_metrics_table.md")
    file_exists = os.path.exists(report_md_path)
    with open(report_md_path, "a", encoding="utf-8") as f:
        if not file_exists:
            f.write("# Leakage-Free K-Fold Cross Validation Performance Table\n\n")
            f.write("| Model | K-Folds | Accuracy % | Precision % | Recall % | F1-Score % |\n")
            f.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        f.write(
            f"| {model_cfg['name'].upper()} | K={k} | {mean_acc*100:.2f}% ± {std_acc*100:.2f}% | "
            f"{mean_prec*100:.2f}% ± {std_prec*100:.2f}% | {mean_rec*100:.2f}% ± {std_rec*100:.2f}% | "
            f"{mean_f1*100:.2f}% ± {std_f1*100:.2f}% |\n"
        )


def run_kfold_cross_validation(args):
    if "augmented" in args.data_dir.lower():
        raise ValueError(
            f"Refusing to run K-Fold on pre-augmented directory '{args.data_dir}'. "
            "Pass clean deduplicated images (e.g., data/processed) so augmentation runs independently per fold."
        )

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    is_colab = os.path.exists("/content")
    drive_mounted = os.path.exists("/content/drive")
    output_root = "/content/drive/MyDrive/dental_research" if (is_colab and args.drive and drive_mounted) else ""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[KFOLD] Scanning clean dataset from: '{args.data_dir}' on device: {device}")

    master_dataset = DentalDataset(
        data_dir=args.data_dir,
        split="all",
        transform=None,
    )

    # Verify zero exact duplicate images exist before K-Fold partitioning
    md5_map: Dict[str, str] = {}
    duplicates = 0
    for img_path, _ in master_dataset.all_samples:
        with open(img_path, "rb") as f:
            digest = hashlib.md5(f.read()).hexdigest()
        if digest in md5_map:
            duplicates += 1
        else:
            md5_map[digest] = img_path
    if duplicates > 0:
        raise ValueError(
            f"Found {duplicates} exact duplicate image(s) (MD5) in '{args.data_dir}'. "
            "Deduplicate before running K-Fold CV to prevent train/val leakage."
        )
    print(f"[KFOLD] Verified {len(master_dataset.all_samples)} unique images (0 exact MD5 duplicates).")

    for k in args.ks:
        run_single_k(
            config=config,
            master_dataset=master_dataset,
            k=k,
            output_root=output_root,
            phase1_epochs=args.phase1_epochs,
            phase2_epochs=args.phase2_epochs,
            device=device,
        )


if __name__ == "__main__":
    run_kfold_cross_validation(parse_kfold_args())
