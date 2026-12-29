# Mei file ha kaneih mei suna run sw dat tho after PDD_Mobilenet_SR_Metrics.py
# [Second execute]
import csv
import json
import os
import random
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


DATASET_ROOT = Path(r"C:\NATHANIAL_CNN\PD_PROJECT\ntua-parkinson-dataset")
OUTPUT_DIR = Path(r"C:\NATHANIAL_CNN\PD_PROJECT\Parkinson_25.12\outputs_mobilenetv2_pytorch_single")
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

EPOCHS = 15
FREEZE_EPOCHS = 3       # Freeze MobileNetV2 backbones for epochs 1..FREEZE_EPOCHS
HEAD_LR = 1e-4          # AttentionPool + projections + classifier
BACKBONE_LR = 2e-5      # Lower LR once MobileNetV2 backbones are unfrozen
WEIGHT_DECAY = 1e-2

SKIP_DIRS = {
    ".git",
    "custom_residual_inception_results",
    "keras_multimodal_results",
    "pytorch_residual_inception_results",
    "results_custom_cnn",
    "results_effnetb2",
    "results_effnetb2_5fold",
    "results_effnetb2_improved",
    "results_effnetb2_single_run",
}

MRI_TOKENS = {
    "mri", "t1", "t2", "flair", "struct", "structural",
    "anat", "anatomical", "slice", "slices", "axial", "coronal", "sagittal",
}
DAT_TOKENS = {
    "dat", "datsacan", "spect", "ioflupane", "dopamine", "striatum",
}

# Guard against oversized fields in legacy manifests
max_int = sys.maxsize
while True:
    try:
        csv.field_size_limit(max_int)
        break
    except OverflowError:
        max_int = int(max_int / 10)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_modality(path: Path, root: Path = DATASET_ROOT) -> str:
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path

    tokens = {
        tok
        for part in rel.parts
        for tok in re.split(r"[^a-z0-9]+", part.lower())
        if tok
    }
    stem_low = path.stem.lower()

    has_mri = bool(tokens & MRI_TOKENS) or any(k in stem_low for k in ("mri", "slice", "t1w", "t2w"))
    has_dat = bool(tokens & DAT_TOKENS) or any(k in stem_low for k in ("datscan", "spect", "ioflupane"))

    if has_mri and not has_dat:
        return "mri"
    if has_dat and not has_mri:
        return "dat"
    return "mri"


def infer_subject_id(path: Path, base_dir: Path) -> str:
    try:
        rel_parts = path.relative_to(base_dir).parts
    except ValueError:
        rel_parts = path.parts
    if len(rel_parts) >= 2:
        return rel_parts[0]
    m = re.search(r"(sub[_-]?\d+|alias[_-]?\d+|ppmi[_-]?\d+|\d{2,})", path.stem.lower())
    return m.group(1) if m else path.stem


def _resolve_path(root: Path, raw_path: str) -> Path | None:
    p = Path(raw_path.strip().strip('"').strip("'"))
    candidates = [p] if p.is_absolute() else [root / p, root.parent / p]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def _parse_label(val: str) -> int | None:
    v = val.strip().lower().replace("_", " ").replace("-", " ")
    if v in {"1", "pd", "pd patients", "parkinson", "parkinsons", "true", "yes"}:
        return 1
    if v in {"0", "npd", "non pd", "non pd patients", "hc", "control", "controls", "false", "no"}:
        return 0
    return None


def index_ntua_dataset(root: Path):
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    subjects = {}

    for manifest_name in ("manifest_clean.csv", "manifest.csv"):
        manifest_path = root / manifest_name
        if not manifest_path.exists():
            continue

        with open(manifest_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}

                path_val = (
                    norm.get("path")
                    or norm.get("filepath")
                    or norm.get("file_path")
                    or norm.get("image_path")
                    or norm.get("img_path")
                    or norm.get("file")
                )
                if not path_val:
                    continue
                resolved = _resolve_path(root, path_val)
                if resolved is None or resolved.suffix.lower() not in IMG_EXTS:
                    continue

                label_raw = (
                    norm.get("label")
                    or norm.get("group")
                    or norm.get("diagnosis")
                    or norm.get("class")
                    or ""
                )
                label = _parse_label(label_raw)
                if label is None:
                    low_parts = {part.lower() for part in resolved.parts}
                    if "pd patients" in low_parts:
                        label = 1
                    elif "non pd patients" in low_parts:
                        label = 0
                    else:
                        continue

                raw_sid = (
                    norm.get("subject_id")
                    or norm.get("alias")
                    or norm.get("patient_id")
                    or norm.get("subject")
                    or infer_subject_id(resolved, root)
                )
                prefix = "PD_" if label == 1 else "NPD_"
                sid = raw_sid if raw_sid.startswith(("PD_", "NPD_")) else f"{prefix}{raw_sid}"

                mod_raw = (norm.get("modality") or norm.get("type") or norm.get("scan_type") or "").lower()
                if mod_raw in {"mri", "dat"}:
                    modality = mod_raw
                elif "dat" in mod_raw or "spect" in mod_raw:
                    modality = "dat"
                elif "mri" in mod_raw:
                    modality = "mri"
                else:
                    modality = infer_modality(resolved, root)

                rec = subjects.setdefault(sid, {"subject_id": sid, "label": label, "mri": [], "dat": []})
                rec[modality].append(str(resolved))

        if subjects:
            break

    if not subjects:
        folder_map = [("Non PD Patients", 0), ("PD Patients", 1)]
        for folder_name, label in folder_map:
            class_dir = root / folder_name
            if not class_dir.exists():
                continue
            for dirpath, dirnames, filenames in os.walk(class_dir):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
                for fn in filenames:
                    p = Path(dirpath) / fn
                    if p.suffix.lower() not in IMG_EXTS:
                        continue
                    raw_sid = infer_subject_id(p, class_dir)
                    prefix = "PD_" if label == 1 else "NPD_"
                    sid = raw_sid if raw_sid.startswith(("PD_", "NPD_")) else f"{prefix}{raw_sid}"
                    rec = subjects.setdefault(sid, {"subject_id": sid, "label": label, "mri": [], "dat": []})
                    rec[infer_modality(p, root)].append(str(p))

    records = []
    for _, info in sorted(subjects.items()):
        info["mri"] = list(dict.fromkeys(info["mri"]))
        info["dat"] = list(dict.fromkeys(info["dat"]))
        if info["mri"] or info["dat"]:
            records.append(info)
    return records


class SubjectMultimodalDataset(Dataset):
    def __init__(self, records, transform, max_mri=16, max_dat=8, is_train=False):
        self.records = records
        self.transform = transform
        self.max_mri = max_mri
        self.max_dat = max_dat
        self.is_train = is_train

    def __len__(self):
        return len(self.records)

    def _sample_paths(self, paths, k):
        if not paths:
            return []
        if len(paths) <= k:
            return paths
        if self.is_train:
            idxs = sorted(random.sample(range(len(paths)), k))
        else:
            idxs = np.linspace(0, len(paths) - 1, k, dtype=int).tolist()
        return [paths[i] for i in idxs]

    def _load_stack(self, paths, k):
        sampled = self._sample_paths(paths, k)
        tensors = []
        for p in sampled:
            with Image.open(p) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                tensors.append(self.transform(img))

        real_count = len(tensors)
        if real_count == 0:
            c, h, w = 3, 224, 224
            return torch.zeros((k, c, h, w)), torch.zeros(k, dtype=torch.bool), False

        mask = torch.zeros(k, dtype=torch.bool)
        mask[:real_count] = True
        while len(tensors) < k:
            tensors.append(torch.zeros_like(tensors[0]))
        return torch.stack(tensors, dim=0), mask, True

    def __getitem__(self, idx):
        rec = self.records[idx]
        mri_x, mri_mask, has_mri = self._load_stack(rec["mri"], self.max_mri)
        dat_x, dat_mask, has_dat = self._load_stack(rec["dat"], self.max_dat)
        return {
            "subject_id": rec["subject_id"],
            "mri": mri_x,
            "mri_mask": mri_mask,
            "has_mri": torch.tensor(has_mri, dtype=torch.float32),
            "dat": dat_x,
            "dat_mask": dat_mask,
            "has_dat": torch.tensor(has_dat, dtype=torch.float32),
            "label": torch.tensor(rec["label"], dtype=torch.float32),
        }


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, feats: torch.Tensor, mask: torch.Tensor):
        scores = self.attn(feats).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1)
        weights = torch.where(mask.any(dim=-1, keepdim=True), weights, torch.zeros_like(weights))
        return torch.sum(feats * weights.unsqueeze(-1), dim=1)


def _build_mobilenet_v2_encoder(pretrained: bool = True):
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v2(weights=weights)
    in_features = net.last_channel
    net.classifier = nn.Identity()
    return net, in_features


class MultimodalMobileNetV2Net(nn.Module):
    def __init__(self, emb_dim: int = 256, dropout: float = 0.3, pretrained: bool = True):
        super().__init__()
        self.mri_encoder, mri_dim = _build_mobilenet_v2_encoder(pretrained=pretrained)
        self.dat_encoder, dat_dim = _build_mobilenet_v2_encoder(pretrained=pretrained)

        self.mri_pool = AttentionPool(mri_dim)
        self.dat_pool = AttentionPool(dat_dim)

        self.mri_proj = nn.Sequential(nn.Linear(mri_dim, emb_dim), nn.LayerNorm(emb_dim), nn.GELU())
        self.dat_proj = nn.Sequential(nn.Linear(dat_dim, emb_dim), nn.LayerNorm(emb_dim), nn.GELU())

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(emb_dim * 2 + 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode_bag(self, encoder, pool, x, mask):
        b, k, c, h, w = x.shape
        feats = encoder(x.view(b * k, c, h, w)).view(b, k, -1)
        return pool(feats, mask)

    def forward(self, mri, mri_mask, has_mri, dat, dat_mask, has_dat):
        mri_feat = self.encode_bag(self.mri_encoder, self.mri_pool, mri, mri_mask)
        dat_feat = self.encode_bag(self.dat_encoder, self.dat_pool, dat, dat_mask)

        mri_emb = self.mri_proj(mri_feat) * has_mri.unsqueeze(-1)
        dat_emb = self.dat_proj(dat_feat) * has_dat.unsqueeze(-1)

        fused = torch.cat([mri_emb, dat_emb, has_mri.unsqueeze(-1), has_dat.unsqueeze(-1)], dim=-1)
        return self.classifier(fused).squeeze(-1)


def set_backbone_trainable(model: MultimodalMobileNetV2Net, trainable: bool):
    for encoder in (model.mri_encoder, model.dat_encoder):
        for param in encoder.parameters():
            param.requires_grad = trainable
        encoder.train(trainable)


def build_optimizer(model: MultimodalMobileNetV2Net, backbone_trainable: bool):
    backbone_params = list(model.mri_encoder.parameters()) + list(model.dat_encoder.parameters())
    head_params = (
        list(model.mri_pool.parameters())
        + list(model.dat_pool.parameters())
        + list(model.mri_proj.parameters())
        + list(model.dat_proj.parameters())
        + list(model.classifier.parameters())
    )
    param_groups = [{"params": head_params, "lr": HEAD_LR}]
    if backbone_trainable:
        param_groups.append({"params": backbone_params, "lr": BACKBONE_LR})
    return torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)


def compute_binary_metrics(targets, probs, threshold=0.5):
    targets = np.asarray(targets, dtype=int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()
    acc = accuracy_score(targets, preds)
    prec = precision_score(targets, preds, zero_division=0)
    rec = recall_score(targets, preds, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    f1 = f1_score(targets, preds, zero_division=0)
    auc = roc_auc_score(targets, probs) if len(np.unique(targets)) > 1 else float("nan")
    ap = average_precision_score(targets, probs) if len(np.unique(targets)) > 1 else float("nan")

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall_sensitivity": float(rec),
        "specificity": float(spec),
        "f1": float(f1),
        "roc_auc": float(auc),
        "pr_auc": float(ap),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def write_metrics_csv(path: Path, metrics_dict: dict):
    fieldnames = list(metrics_dict.keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(metrics_dict)


def print_metrics_block(title: str, metrics_dict: dict):
    print(f"\n=== {title} ===")
    for k, v in metrics_dict.items():
        if isinstance(v, float):
            print(f"  {k:20s}: {v:.4f}")
        else:
            print(f"  {k:20s}: {v}")


def save_training_curves(history_rows, out_dir: Path, freeze_epochs: int):
    epochs = [r["epoch"] for r in history_rows]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # Loss
    axes[0, 0].plot(epochs, [r["train_loss"] for r in history_rows], marker="o", markersize=3, label="Train")
    axes[0, 0].plot(epochs, [r["val_loss"] for r in history_rows], marker="s", markersize=3, linestyle="--", label="Val")
    if 0 < freeze_epochs < len(epochs):
        axes[0, 0].axvline(freeze_epochs + 0.5, color="red", linestyle=":", label="Unfreeze")
    axes[0, 0].set_title("Loss per Epoch")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("BCEWithLogitsLoss")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # Accuracy
    axes[0, 1].plot(epochs, [r["train_acc"] for r in history_rows], marker="o", markersize=3, label="Train")
    axes[0, 1].plot(epochs, [r["val_acc"] for r in history_rows], marker="s", markersize=3, linestyle="--", label="Val")
    if 0 < freeze_epochs < len(epochs):
        axes[0, 1].axvline(freeze_epochs + 0.5, color="red", linestyle=":")
    axes[0, 1].set_title("Accuracy per Epoch")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # F1
    axes[1, 0].plot(epochs, [r["train_f1"] for r in history_rows], marker="o", markersize=3, label="Train")
    axes[1, 0].plot(epochs, [r["val_f1"] for r in history_rows], marker="s", markersize=3, linestyle="--", label="Val")
    if 0 < freeze_epochs < len(epochs):
        axes[1, 0].axvline(freeze_epochs + 0.5, color="red", linestyle=":")
    axes[1, 0].set_title("F1 Score per Epoch")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("F1")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # ROC-AUC
    axes[1, 1].plot(epochs, [r["train_auc"] for r in history_rows], marker="o", markersize=3, label="Train")
    axes[1, 1].plot(epochs, [r["val_auc"] for r in history_rows], marker="s", markersize=3, linestyle="--", label="Val")
    if 0 < freeze_epochs < len(epochs):
        axes[1, 1].axvline(freeze_epochs + 0.5, color="red", linestyle=":")
    axes[1, 1].set_title("ROC-AUC per Epoch")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("ROC-AUC")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=200)
    plt.close(fig)


def save_val_graphs(val_rows, out_dir: Path):
    targets = np.array([r["label"] for r in val_rows], dtype=int)
    probs = np.array([r["prob"] for r in val_rows], dtype=float)
    preds = (probs >= 0.5).astype(int)

    # 1. ROC + Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    if len(np.unique(targets)) > 1:
        fpr, tpr, _ = roc_curve(targets, probs)
        auc = roc_auc_score(targets, probs)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"Val ROC-AUC = {auc:.3f}")
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
        axes[0].legend(loc="lower right")
    axes[0].set_title("Validation ROC Curve (PyTorch Single Run)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(True, alpha=0.3)

    cm = confusion_matrix(targets, preds, labels=[0, 1])
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Validation Confusion Matrix (thr=0.5)")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["NPD (0)", "PD (1)"])
    axes[1].set_yticklabels(["NPD (0)", "PD (1)"])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "val_roc_and_cm.png", dpi=200)
    plt.close(fig)

    # 2. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    if len(np.unique(targets)) > 1:
        prec, rec, _ = precision_recall_curve(targets, probs)
        ap = average_precision_score(targets, probs)
        ax.plot(rec, prec, linewidth=2, label=f"Val PR-AUC = {ap:.3f}")
        ax.legend(loc="lower left")
    ax.set_title("Validation Precision-Recall Curve")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "val_pr_curve.png", dpi=200)
    plt.close(fig)


def save_metrics_bar(metrics_dict: dict, out_dir: Path):
    keys = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "pr_auc"]
    labels = ["Acc", "Prec", "Sens", "Spec", "F1", "AUC", "PR-AUC"]
    vals = [float(metrics_dict.get(k, np.nan)) for k in keys]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    bars = ax.bar(np.arange(len(keys)), vals)
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Best Validation Metrics (PyTorch Single Run)")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, v in zip(bars, vals):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "val_metrics_bar.png", dpi=200)
    plt.close(fig)


def main():
    seed_everything(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Using device: {device} | Freeze epochs: {FREEZE_EPOCHS}/{EPOCHS} | "
        f"Output dir: {OUTPUT_DIR}"
    )

    records = index_ntua_dataset(DATASET_ROOT)
    if len(records) < 5:
        raise RuntimeError(
            f"Found only {len(records)} subjects under {DATASET_ROOT}. "
            "Verify manifest_clean.csv / manifest.csv or PD Patients / Non PD Patients folders."
        )

    mri_total = sum(len(r["mri"]) for r in records)
    dat_total = sum(len(r["dat"]) for r in records)
    pd_count = sum(1 for r in records if r["label"] == 1)
    npd_count = sum(1 for r in records if r["label"] == 0)
    print(
        f"Subjects: {len(records)} (PD={pd_count}, NPD={npd_count}) | "
        f"MRI slices: {mri_total} | DaT images: {dat_total}"
    )

    y = np.array([r["label"] for r in records])
    tr_recs, va_recs = train_test_split(
        records, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Single split -> Train: {len(tr_recs)} subjects | Val: {len(va_recs)} subjects")

    tr_pd = sum(1 for r in tr_recs if r["label"] == 1)
    tr_npd = sum(1 for r in tr_recs if r["label"] == 0)
    pos_weight = torch.tensor([tr_npd / max(1, tr_pd)], device=device)

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    tr_ds = SubjectMultimodalDataset(tr_recs, train_tf, max_mri=16, max_dat=8, is_train=True)
    va_ds = SubjectMultimodalDataset(va_recs, val_tf, max_mri=16, max_dat=8, is_train=False)

    tr_loader = DataLoader(tr_ds, batch_size=4, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=4, shuffle=False, num_workers=0)

    model = MultimodalMobileNetV2Net(emb_dim=256, dropout=0.3, pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    backbone_trainable = FREEZE_EPOCHS <= 0
    set_backbone_trainable(model, backbone_trainable)
    optimizer = build_optimizer(model, backbone_trainable=backbone_trainable)

    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    best_probs, best_targets, best_sids = None, None, None
    best_train_metrics = None
    last_val_metrics = None
    history_rows = []

    for epoch in range(1, EPOCHS + 1):
        should_unfreeze = epoch > FREEZE_EPOCHS and not backbone_trainable
        if should_unfreeze:
            backbone_trainable = True
            set_backbone_trainable(model, True)
            optimizer = build_optimizer(model, backbone_trainable=True)
            print(f"[Epoch {epoch:02d}] Unfroze MobileNetV2 backbones (backbone_lr={BACKBONE_LR}, head_lr={HEAD_LR})")

        model.train()
        # Keep frozen BatchNorm/Dropout stats in eval mode during warmup so feature shifts stay small
        if not backbone_trainable:
            model.mri_encoder.eval()
            model.dat_encoder.eval()

        tr_losses, tr_probs, tr_targets = [], [], []
        for batch in tr_loader:
            optimizer.zero_grad()
            logits = model(
                batch["mri"].to(device), batch["mri_mask"].to(device), batch["has_mri"].to(device),
                batch["dat"].to(device), batch["dat_mask"].to(device), batch["has_dat"].to(device),
            )
            labels = batch["label"].to(device)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            tr_losses.append(float(loss.item()))
            tr_probs.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
            tr_targets.extend(batch["label"].numpy().tolist())

        model.eval()
        va_losses, probs, targets, sids = [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                logits = model(
                    batch["mri"].to(device), batch["mri_mask"].to(device), batch["has_mri"].to(device),
                    batch["dat"].to(device), batch["dat_mask"].to(device), batch["has_dat"].to(device),
                )
                loss = criterion(logits, batch["label"].to(device))
                va_losses.append(float(loss.item()))
                probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
                targets.extend(batch["label"].numpy().tolist())
                sids.extend(batch["subject_id"])

        tr_loss = float(np.mean(tr_losses)) if tr_losses else float("nan")
        va_loss = float(np.mean(va_losses)) if va_losses else float("nan")
        tr_metrics = compute_binary_metrics(tr_targets, tr_probs)
        ep_metrics = compute_binary_metrics(targets, probs)
        last_val_metrics = ep_metrics
        stage = "frozen" if not backbone_trainable else "finetune"

        history_rows.append({
            "epoch": epoch,
            "stage": stage,
            "train_loss": tr_loss,
            "train_acc": tr_metrics["accuracy"],
            "train_prec": tr_metrics["precision"],
            "train_sens": tr_metrics["recall_sensitivity"],
            "train_spec": tr_metrics["specificity"],
            "train_f1": tr_metrics["f1"],
            "train_auc": tr_metrics["roc_auc"],
            "train_pr_auc": tr_metrics["pr_auc"],
            "val_loss": va_loss,
            "val_acc": ep_metrics["accuracy"],
            "val_prec": ep_metrics["precision"],
            "val_sens": ep_metrics["recall_sensitivity"],
            "val_spec": ep_metrics["specificity"],
            "val_f1": ep_metrics["f1"],
            "val_auc": ep_metrics["roc_auc"],
            "val_pr_auc": ep_metrics["pr_auc"],
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} [{stage:8s}] | "
            f"TrainLoss={tr_loss:.4f} TrainAcc={tr_metrics['accuracy']:.3f} TrainF1={tr_metrics['f1']:.3f} TrainAUC={tr_metrics['roc_auc']:.3f} | "
            f"ValLoss={va_loss:.4f} ValAcc={ep_metrics['accuracy']:.3f} ValF1={ep_metrics['f1']:.3f} ValAUC={ep_metrics['roc_auc']:.3f}"
        )

        if ep_metrics["f1"] >= best_f1:
            best_f1 = ep_metrics["f1"]
            best_epoch = epoch
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_probs, best_targets, best_sids = probs, targets, sids
            best_train_metrics = tr_metrics

    if best_state is not None:
        torch.save(best_state, OUTPUT_DIR / "mobilenetv2_pytorch_single_best.pt")

    best_metrics = compute_binary_metrics(best_targets, best_probs)
    val_rows = [
        {
            "subject_id": sid,
            "label": int(t),
            "prob": float(p),
            "pred": int(p >= 0.5),
        }
        for sid, t, p in zip(best_sids, best_targets, best_probs)
    ]

    history_fields = [
        "epoch", "stage",
        "train_loss", "train_acc", "train_prec", "train_sens", "train_spec", "train_f1", "train_auc", "train_pr_auc",
        "val_loss", "val_acc", "val_prec", "val_sens", "val_spec", "val_f1", "val_auc", "val_pr_auc",
    ]
    with open(OUTPUT_DIR / "epoch_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(history_rows)

    with open(OUTPUT_DIR / "val_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subject_id", "label", "prob", "pred"])
        writer.writeheader()
        writer.writerows(val_rows)

    best_csv_row = {"best_epoch": best_epoch, **{f"val_{k}": v for k, v in best_metrics.items()}}
    write_metrics_csv(OUTPUT_DIR / "best_val_metrics.csv", best_csv_row)

    if best_train_metrics is not None:
        write_metrics_csv(
            OUTPUT_DIR / "best_epoch_train_metrics.csv",
            {"best_epoch": best_epoch, **{f"train_{k}": v for k, v in best_train_metrics.items()}},
        )

    if last_val_metrics is not None:
        write_metrics_csv(
            OUTPUT_DIR / "final_val_metrics.csv",
            {"final_epoch": EPOCHS, **{f"val_{k}": v for k, v in last_val_metrics.items()}},
        )

    report = {
        "backbone": "MobileNetV2 (PyTorch, Single Split, Two-Stage Fine-Tune)",
        "epochs": EPOCHS,
        "freeze_epochs": FREEZE_EPOCHS,
        "head_lr": HEAD_LR,
        "backbone_lr": BACKBONE_LR,
        "best_epoch": best_epoch,
        "n_subjects_total": len(records),
        "n_train": len(tr_recs),
        "n_val": len(va_recs),
        "best_epoch_train_metrics": best_train_metrics,
        "best_val_metrics": best_metrics,
        "final_val_metrics": last_val_metrics,
    }
    with open(OUTPUT_DIR / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_training_curves(history_rows, OUTPUT_DIR, freeze_epochs=FREEZE_EPOCHS)
    save_val_graphs(val_rows, OUTPUT_DIR)
    save_metrics_bar(best_metrics, OUTPUT_DIR)

    print_metrics_block(f"Best Epoch ({best_epoch}) Train Metrics", best_train_metrics or {})
    print_metrics_block(f"Best Epoch ({best_epoch}) Validation Metrics", best_metrics)
    print_metrics_block(f"Final Epoch ({EPOCHS}) Validation Metrics", last_val_metrics or {})
    print(f"\nSaved metrics, CSVs, checkpoint, and graphs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()