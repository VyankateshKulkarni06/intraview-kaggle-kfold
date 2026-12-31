import os
import sys
import csv
import time
import yaml
import json
import hashlib
import argparse
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from typing import List, Dict, Any, Tuple, Optional
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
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
    roc_auc_score,
    average_precision_score,
)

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
        help="Path to the model YAML configuration file (e.g., src/configs/mobilenetv3_small.yaml)",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--k",
        type=int,
        help="Single number of folds (K >= 2, e.g., 5, 7, 9, 10).",
    )
    group.add_argument(
        "--ks",
        type=int,
        nargs="+",
        help="List of fold counts to run (e.g., --ks 5 or --ks 2 3 5 7 9 10).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed",
        help="Path to clean deduplicated dataset (default: data/processed). Must NOT be pre-augmented.",
    )
    parser.add_argument(
        "--phase1-epochs",
        type=int,
        default=5,
        help="Head-only calibration epochs per fold (default: 5).",
    )
    parser.add_argument(
        "--phase2-epochs",
        type=int,
        default=15,
        help="Full fine-tuning epochs per fold (default: 15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Root output directory (default: outputs).",
    )
    parser.add_argument(
        "--drive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Redirect outputs to Google Drive when running on Colab (default: True).",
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

    def __init__(self, samples: List[Tuple[str, int]], indices: List[int], transform: Any):
        self.samples = samples
        self.indices = indices
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        original_idx = self.indices[idx]
        image_path, label = self.samples[original_idx]
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            augmented = self.transform(image=np.array(image))
            image_tensor = augmented["image"]
        else:
            image_tensor = torch.from_numpy(np.array(image).transpose(2, 0, 1)).float() / 255.0

        return image_tensor, label


def audit_dataset(data_dir: str, classes: List[str], audit_dir: str) -> List[Tuple[str, int, str]]:
    """
    Verifies all 8 class directories, detects corrupted/unreadable images,
    detects exact MD5 duplicates, and saves manifest/class_distribution/duplicate/integrity reports.
    Returns list of (image_path, label_idx, md5_hash).
    """
    os.makedirs(audit_dir, exist_ok=True)
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

    manifest_rows = []
    corrupted = []
    duplicates = []
    md5_seen: Dict[str, str] = {}
    class_counts = {c: 0 for c in classes}
    valid_samples: List[Tuple[str, int, str]] = []

    for label_idx, cls in enumerate(classes):
        cls_dir = os.path.join(data_dir, cls)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Missing expected class directory: '{cls_dir}'")
        files = sorted([f for f in os.listdir(cls_dir) if f.lower().endswith(valid_exts)])
        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            # Integrity check
            try:
                with Image.open(fpath) as im:
                    im.verify()
            except Exception as exc:
                corrupted.append({"path": fpath, "class": cls, "error": str(exc)})
                continue

            with open(fpath, "rb") as f:
                digest = hashlib.md5(f.read()).hexdigest()

            is_dup = digest in md5_seen
            if is_dup:
                duplicates.append({"path": fpath, "duplicate_of": md5_seen[digest], "md5": digest, "class": cls})
            else:
                md5_seen[digest] = fpath

            class_counts[cls] += 1
            valid_samples.append((fpath, label_idx, digest))
            manifest_rows.append({
                "image_path": fpath,
                "class_name": cls,
                "label_idx": label_idx,
                "md5": digest,
                "is_duplicate": is_dup,
            })

    # Save dataset_manifest.csv
    with open(os.path.join(audit_dir, "dataset_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "class_name", "label_idx", "md5", "is_duplicate"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    total = sum(class_counts.values())
    with open(os.path.join(audit_dir, "class_distribution.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name", "count", "percentage"])
        for cls in classes:
            pct = (class_counts[cls] / total * 100.0) if total > 0 else 0.0
            writer.writerow([cls, class_counts[cls], f"{pct:.2f}"])

    with open(os.path.join(audit_dir, "duplicate_report.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "exact_md5_duplicate_count": len(duplicates),
                "duplicates": duplicates,
                "note": "Exact MD5 duplicate check only. Patient-level independence cannot be guaranteed without patient/visit IDs.",
            },
            f,
            indent=2,
        )

    imbalance_ratio = (
        round(max(class_counts.values()) / min(class_counts.values()), 2)
        if min(class_counts.values()) > 0
        else None
    )
    integrity = {
        "data_dir": data_dir,
        "total_valid_images": total,
        "corrupted_image_count": len(corrupted),
        "corrupted_images": corrupted,
        "exact_md5_duplicate_count": len(duplicates),
        "class_counts": class_counts,
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "patient_ids_available": False,
        "patient_level_split_status": "UNAVAILABLE_IMAGE_LEVEL_INDEPENDENCE_ASSUMED",
    }
    with open(os.path.join(audit_dir, "integrity_report.json"), "w", encoding="utf-8") as f:
        json.dump(integrity, f, indent=2)

    if corrupted:
        print(f"[AUDIT][WARN] Skipped {len(corrupted)} corrupted/unreadable image(s).")
    if duplicates:
        raise ValueError(
            f"[AUDIT][ERROR] Found {len(duplicates)} exact duplicate image(s) (MD5) in '{data_dir}'. "
            f"See {os.path.join(audit_dir, 'duplicate_report.json')}. Deduplicate before K-Fold CV."
        )
    print(f"[AUDIT][OK] {total} unique valid images across {len(classes)} classes (imbalance ratio: {imbalance_ratio}x).")
    return valid_samples


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    classes: List[str],
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Computes comprehensive classification metrics, handling undefined metrics gracefully (None).
    Returns (metrics_dict, raw_cm, normalized_cm, cls_report_dict).
    """
    n_classes = len(classes)
    labels_all = list(range(n_classes))
    raw_cm = confusion_matrix(y_true, y_pred, labels=labels_all)
    with np.errstate(divide="ignore", invalid="ignore"):
        row_sums = raw_cm.sum(axis=1, keepdims=True)
        norm_cm = np.divide(raw_cm.astype(float), row_sums, out=np.zeros_like(raw_cm, dtype=float), where=row_sums != 0)

    cls_report = classification_report(
        y_true, y_pred, labels=labels_all, target_names=classes, output_dict=True, zero_division=0
    )

    # Per-class specificity: TN / (TN + FP)
    per_class_spec = {}
    supports = raw_cm.sum(axis=1)
    total = raw_cm.sum()
    spec_vals = []
    spec_weights = []
    for i, cls in enumerate(classes):
        tp = raw_cm[i, i]
        fp = raw_cm[:, i].sum() - tp
        fn = raw_cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        denom = tn + fp
        spec = float(tn / denom) if denom > 0 else None
        per_class_spec[cls] = spec
        if spec is not None:
            spec_vals.append(spec)
            spec_weights.append(supports[i])

    macro_spec = float(np.mean(spec_vals)) if spec_vals else None
    weighted_spec = float(np.average(spec_vals, weights=spec_weights)) if (spec_vals and sum(spec_weights) > 0) else None

    # Top-2 accuracy
    top2 = np.argsort(y_probs, axis=1)[:, -2:]
    top2_acc = float(np.mean([y_true[i] in top2[i] for i in range(len(y_true))]))

    # Cross-entropy loss
    try:
        ce_loss = float(log_loss(y_true, y_probs, labels=labels_all))
    except Exception:
        ce_loss = None

    # ROC-AUC and PR-AUC (per-class & macro where mathematically valid)
    y_true_oh = np.eye(n_classes)[y_true]
    per_class_roc_auc = {}
    per_class_pr_auc = {}
    valid_roc, valid_pr = [], []
    for i, cls in enumerate(classes):
        if len(np.unique(y_true_oh[:, i])) == 2:
            r_auc = float(roc_auc_score(y_true_oh[:, i], y_probs[:, i]))
            p_auc = float(average_precision_score(y_true_oh[:, i], y_probs[:, i]))
            per_class_roc_auc[cls] = r_auc
            per_class_pr_auc[cls] = p_auc
            valid_roc.append(r_auc)
            valid_pr.append(p_auc)
        else:
            per_class_roc_auc[cls] = None
            per_class_pr_auc[cls] = None

    metrics = {
        "num_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "top2_accuracy": top2_acc,
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_micro": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_micro": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "specificity_macro": macro_spec,
        "specificity_weighted": weighted_spec,
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "cross_entropy_loss": ce_loss,
        "roc_auc_macro": float(np.mean(valid_roc)) if valid_roc else None,
        "pr_auc_macro": float(np.mean(valid_pr)) if valid_pr else None,
        "per_class_specificity": per_class_spec,
        "per_class_roc_auc": per_class_roc_auc,
        "per_class_pr_auc": per_class_pr_auc,
    }
    return metrics, raw_cm, norm_cm, cls_report


def save_fold_plots(history_csv: str, plots_dir: str):
    """Generates loss, accuracy, and LR curves if matplotlib is available."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    if not os.path.isfile(history_csv):
        return
    with open(history_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    os.makedirs(plots_dir, exist_ok=True)
    epochs = [int(r["epoch"]) for r in rows]
    tr_loss = [float(r["train_loss"]) for r in rows]
    va_loss = [float(r["val_loss"]) for r in rows]
    tr_acc = [float(r["train_accuracy"]) for r in rows]
    va_acc = [float(r["val_accuracy"]) for r in rows]
    lrs = [float(r["learning_rate"]) for r in rows]

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, tr_loss, label="Train Loss")
    plt.plot(epochs, va_loss, label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training vs Validation Loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "loss_curve.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, tr_acc, label="Train Acc")
    plt.plot(epochs, va_acc, label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Training vs Validation Accuracy")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "accuracy_curve.png"), dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(epochs, lrs, label="Learning Rate", color="tab:green")
    plt.xlabel("Epoch"); plt.ylabel("LR"); plt.title("Learning Rate Schedule")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "lr_curve.png"), dpi=150)
    plt.close()


@torch.no_grad()
def collect_fold_predictions(
    model: nn.Module,
    val_loader: DataLoader,
    samples: List[Tuple[str, int]],
    test_indices: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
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
        img_path, _ = samples[int(orig_idx)]
        records.append({
            "image_path": img_path,
            "true_label": int(y_true[i]),
            "pred_label": int(y_pred[i]),
            "correct": bool(y_true[i] == y_pred[i]),
            "probs": [round(float(p), 6) for p in y_probs[i]],
        })
    return y_true, y_pred, y_probs, records


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    input_size: int,
    device: torch.device,
    batch_sizes: Tuple[int, ...] = (1, 32),
    warmup: int = 20,
    iters: int = 100,
) -> Dict[str, Any]:
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    out = {
        "device_type": device.type,
        "hardware": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_params": int(total_params),
        "model_size_mb": round(float(model_size_mb), 3),
        "batches": {},
    }

    for bs in batch_sizes:
        dummy = torch.randn(bs, 3, input_size, input_size, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        lat_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.array(lat_ms)
        peak_mem_mb = (
            round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2)
            if device.type == "cuda"
            else None
        )
        out["batches"][f"batch_{bs}"] = {
            "batch_size": bs,
            "mean_latency_ms": round(float(np.mean(arr)), 3),
            "median_latency_ms": round(float(np.median(arr)), 3),
            "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
            "throughput_img_s": round(float(bs * 1000.0 / np.mean(arr)), 2),
            "peak_memory_mb": peak_mem_mb,
        }
    return out


def save_confusion_matrix_csv(cm: np.ndarray, classes: List[str], out_path: str):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + classes)
        for i, cls in enumerate(classes):
            writer.writerow([cls] + [round(float(v), 6) if isinstance(v, float) else int(v) for v in cm[i]])


def run_single_k(
    config: Dict[str, Any],
    valid_samples: List[Tuple[str, int, str]],
    k: int,
    output_root: str,
    phase1_epochs: int,
    phase2_epochs: int,
    base_seed: int,
    device: torch.device,
):
    model_cfg = config["model"]
    train_cfg = config["training"]
    data_cfg = config["data"]
    paths_cfg = config["paths"]
    input_size = data_cfg.get("input_size", 224)
    classes = DentalDataset.CLASSES

    samples_pair = [(p, l) for p, l, _ in valid_samples]
    paths = [p for p, _, _ in valid_samples]
    labels = np.array([l for _, l, _ in valid_samples])
    hashes = [h for _, _, h in valid_samples]

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=base_seed)
    train_transform = get_transforms(input_size=input_size, is_train=True)
    val_transform = get_transforms(input_size=input_size, is_train=False)

    k_dir = os.path.join(output_root, "kfold", f"k{k}")
    os.makedirs(k_dir, exist_ok=True)

    fold_metrics_list = []
    oof_records = []
    oof_true, oof_pred, oof_probs = [], [], []

    print(f"\n[KFOLD] Starting Leakage-Free Stratified {k}-Fold CV on {len(samples_pair)} clean images...")

    for fold, (train_idx, val_idx) in enumerate(skf.split(paths, labels)):
        # Strict disjointness & hash-level leakage check per fold
        assert len(set(train_idx) & set(val_idx)) == 0, f"Index leakage in fold {fold + 1}!"
        train_hashes = {hashes[i] for i in train_idx}
        val_hashes = {hashes[i] for i in val_idx}
        assert len(train_hashes & val_hashes) == 0, f"Hash leakage in fold {fold + 1}!"

        set_seed(base_seed + fold)
        fold_dir = os.path.join(k_dir, f"fold_{fold + 1}")
        fold_plots_dir = os.path.join(fold_dir, "plots")
        os.makedirs(fold_plots_dir, exist_ok=True)

        fold_name = f"kfold_{model_cfg['name']}_k{k}_fold{fold + 1}"
        log_dir = os.path.join(output_root, paths_cfg.get("log_dir", "logs"))
        logger = ExperimentLogger(log_dir=log_dir, experiment_name=fold_name, use_tensorboard=False)

        # Save fold split & augmentation metadata
        aug_meta = {
            "fold": fold + 1,
            "k": k,
            "seed": base_seed + fold,
            "train_count": int(len(train_idx)),
            "val_count": int(len(val_idx)),
            "train_transforms": str(train_transform),
            "val_transforms": str(val_transform),
            "flips_enabled": False,
        }
        with open(os.path.join(fold_dir, "augmentation_config.json"), "w", encoding="utf-8") as f:
            json.dump(aug_meta, f, indent=2)

        with open(os.path.join(fold_dir, "fold_splits.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "train_indices": train_idx.tolist(),
                    "val_indices": val_idx.tolist(),
                    "train_images": [paths[i] for i in train_idx],
                    "val_images": [paths[i] for i in val_idx],
                },
                f,
                indent=2,
            )

        train_subset = DentalSubsetWrapper(samples_pair, train_idx.tolist(), train_transform)
        val_subset = DentalSubsetWrapper(samples_pair, val_idx.tolist(), val_transform)

        train_subset_labels = [labels[idx] for idx in train_idx]
        class_counts = np.bincount(train_subset_labels, minlength=len(classes))
        sample_weights = np.array([1.0 / class_counts[label] for label in train_subset_labels])
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_weights).double(),
            num_samples=len(sample_weights),
            replacement=True,
        )

        batch_size = train_cfg.get("batch_size", 32)
        num_workers = data_cfg.get("num_workers", 2)
        train_loader = DataLoader(train_subset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True)
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

        # Fresh ImageNet pretrained model per fold (never loads any existing .pth checkpoint)
        model = create_model(
            model_name=model_cfg["name"],
            pretrained=True,
            num_classes=model_cfg.get("num_classes", len(classes)),
            img_size=input_size,
        )

        loss_class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float32)
        loss_class_weights = (loss_class_weights / loss_class_weights.sum() * len(classes)).to(device)
        loss_fn = nn.CrossEntropyLoss(weight=loss_class_weights)

        fold_ckpt_dir = os.path.join(output_root, "checkpoints", "kfold", model_cfg["name"], f"k{k}_fold{fold + 1}")
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_fn=loss_fn,
            logger=logger,
            device=device,
            checkpoint_dir=fold_ckpt_dir,
            early_stopping_patience=train_cfg.get("early_stopping_patience", 7),
            grad_clip_norm=train_cfg.get("gradient_clip_max_norm", 1.0),
            amp=train_cfg.get("amp", True),
        )

        best_ckpt = os.path.join(fold_ckpt_dir, "best_model.pth")
        fold_metrics_path = os.path.join(fold_dir, "metrics.json")

        if os.path.isfile(best_ckpt) and os.path.isfile(fold_metrics_path):
            print(f"[KFOLD K={k}] Fold {fold + 1}/{k} already completed — resuming from saved checkpoint.")
            trainer.load_checkpoint(best_ckpt)
        else:
            t_start = time.perf_counter()
            trainer.fit(
                phase1_epochs=phase1_epochs,
                phase2_epochs=phase2_epochs,
                phase1_lr=float(train_cfg.get("phase1_lr", 1e-3)),
                phase2_lr=float(train_cfg.get("phase2_lr", 1e-4)),
                weight_decay=float(train_cfg.get("weight_decay", 0.01)),
                warmup_epochs=3,
            )
            train_wall_sec = round(time.perf_counter() - t_start, 2)
            trainer.load_checkpoint(best_ckpt)

            # Copy training_logs.csv into fold folder and plot curves
            src_csv = os.path.join(log_dir, fold_name, "training_logs.csv")
            dst_csv = os.path.join(fold_dir, "training_history.csv")
            if os.path.isfile(src_csv):
                with open(src_csv, "r", encoding="utf-8") as fin, open(dst_csv, "w", encoding="utf-8") as fout:
                    fout.write(fin.read())
                save_fold_plots(dst_csv, fold_plots_dir)
            logger.info(f"[FOLD {fold + 1}] Training wall time: {train_wall_sec}s")

        y_true_f, y_pred_f, y_probs_f, pred_records = collect_fold_predictions(model, val_loader, samples_pair, val_idx, device)
        metrics_f, raw_cm, norm_cm, cls_report = compute_comprehensive_metrics(y_true_f, y_pred_f, y_probs_f, classes)
        metrics_f["inference_benchmark"] = benchmark_inference(model, input_size=input_size, device=device)

        with open(fold_metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_f, f, indent=2)
        with open(os.path.join(fold_dir, "predictions.json"), "w", encoding="utf-8") as f:
            json.dump(pred_records, f, indent=2)
        save_confusion_matrix_csv(raw_cm, classes, os.path.join(fold_dir, "confusion_matrix.csv"))
        save_confusion_matrix_csv(norm_cm, classes, os.path.join(fold_dir, "confusion_matrix_normalized.csv"))

        with open(os.path.join(fold_dir, "classification_report.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["class_name", "precision", "recall", "f1_score", "support", "specificity", "roc_auc", "pr_auc"])
            for cls in classes:
                row = cls_report[cls]
                writer.writerow([
                    cls,
                    round(row["precision"], 6),
                    round(row["recall"], 6),
                    round(row["f1-score"], 6),
                    int(row["support"]),
                    metrics_f["per_class_specificity"][cls],
                    metrics_f["per_class_roc_auc"][cls],
                    metrics_f["per_class_pr_auc"][cls],
                ])

        fold_metrics_list.append(metrics_f)
        oof_records.extend(pred_records)
        oof_true.append(y_true_f)
        oof_pred.append(y_pred_f)
        oof_probs.append(y_probs_f)

        print(
            f"[KFOLD K={k}] Fold {fold + 1}/{k} DONE | "
            f"Acc={metrics_f['accuracy']*100:.2f}% | MacroF1={metrics_f['f1_macro']*100:.2f}% | "
            f"BalAcc={metrics_f['balanced_accuracy']*100:.2f}%"
        )
        logger.close()

    # Aggregate metrics across folds (mean ± std)
    agg_keys = [
        "accuracy", "balanced_accuracy", "top2_accuracy",
        "precision_macro", "precision_micro", "precision_weighted",
        "recall_macro", "recall_micro", "recall_weighted",
        "f1_macro", "f1_micro", "f1_weighted",
        "specificity_macro", "specificity_weighted",
        "cohen_kappa", "mcc", "cross_entropy_loss",
        "roc_auc_macro", "pr_auc_macro",
    ]
    summary = {"model_name": model_cfg["name"], "k": k, "completed_folds": len(fold_metrics_list), "metrics": {}}
    for key in agg_keys:
        vals = [m[key] for m in fold_metrics_list if m.get(key) is not None]
        summary["metrics"][key] = {
            "mean": float(np.mean(vals)) if vals else None,
            "std": float(np.std(vals)) if vals else None,
            "n_valid_folds": len(vals),
        }

    # Combined out-of-fold evaluation
    oof_y_true = np.concatenate(oof_true)
    oof_y_pred = np.concatenate(oof_pred)
    oof_y_probs = np.concatenate(oof_probs)
    oof_metrics, oof_raw_cm, oof_norm_cm, _ = compute_comprehensive_metrics(oof_y_true, oof_y_pred, oof_y_probs, classes)
    summary["out_of_fold_metrics"] = oof_metrics

    with open(os.path.join(k_dir, "aggregate_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(k_dir, "out_of_fold_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(oof_records, f, indent=2)
    save_confusion_matrix_csv(oof_raw_cm, classes, os.path.join(k_dir, "oof_confusion_matrix.csv"))
    save_confusion_matrix_csv(oof_norm_cm, classes, os.path.join(k_dir, "oof_confusion_matrix_normalized.csv"))

    # Also update global aggregate CSV/MD under outputs/reports/
    reports_dir = os.path.join(output_root, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    csv_path = os.path.join(reports_dir, "complete_metrics_table.csv")
    write_header = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["model", "k", "accuracy_mean", "accuracy_std", "f1_macro_mean", "f1_macro_std", "balanced_acc_mean", "mcc_mean", "kappa_mean"])
        w.writerow([
            model_cfg["name"], k,
            summary["metrics"]["accuracy"]["mean"], summary["metrics"]["accuracy"]["std"],
            summary["metrics"]["f1_macro"]["mean"], summary["metrics"]["f1_macro"]["std"],
            summary["metrics"]["balanced_accuracy"]["mean"],
            summary["metrics"]["mcc"]["mean"],
            summary["metrics"]["cohen_kappa"]["mean"],
        ])

    md_path = os.path.join(reports_dir, "complete_metrics_table.md")
    md_header = not os.path.isfile(md_path)
    with open(md_path, "a", encoding="utf-8") as f:
        if md_header:
            f.write("# Leakage-Free K-Fold Cross-Validation Results\n\n")
            f.write("| Model | K | Accuracy (%) | Macro F1 (%) | Balanced Acc (%) | MCC | Kappa |\n")
            f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        am = summary["metrics"]
        f.write(
            f"| {model_cfg['name']} | {k} | "
            f"{am['accuracy']['mean']*100:.2f} ± {am['accuracy']['std']*100:.2f} | "
            f"{am['f1_macro']['mean']*100:.2f} ± {am['f1_macro']['std']*100:.2f} | "
            f"{am['balanced_accuracy']['mean']*100:.2f} ± {am['balanced_accuracy']['std']*100:.2f} | "
            f"{am['mcc']['mean']:.4f} | {am['cohen_kappa']['mean']:.4f} |\n"
        )


def run_kfold_cross_validation(args):
    if any(bad in args.data_dir.lower() for bad in ("augmented", "processed_val")):
        raise ValueError(
            f"Refusing to run K-Fold on '{args.data_dir}'. "
            "Pass clean deduplicated images (e.g., /kaggle/input/dental-kfold-data/processed)."
        )

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    is_colab = os.path.exists("/content")
    drive_mounted = os.path.exists("/content/drive")
    output_root = "/content/drive/MyDrive/dental_research" if (is_colab and args.drive and drive_mounted) else args.output_dir
    os.makedirs(output_root, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[KFOLD] Device: {device} | Data: '{args.data_dir}' | Outputs: '{output_root}'")

    valid_samples = audit_dataset(args.data_dir, DentalDataset.CLASSES, os.path.join(output_root, "dataset_audit"))

    for k in args.ks:
        run_single_k(
            config=config,
            valid_samples=valid_samples,
            k=k,
            output_root=output_root,
            phase1_epochs=args.phase1_epochs,
            phase2_epochs=args.phase2_epochs,
            base_seed=args.seed,
            device=device,
        )


if __name__ == "__main__":
    run_kfold_cross_validation(parse_kfold_args())
