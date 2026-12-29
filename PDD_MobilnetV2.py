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
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


DATASET_ROOT = Path(r"C:\NATHANIAL_CNN\PD_PROJECT\ntua-parkinson-dataset")
OUTPUT_DIR = Path(r"C:\NATHANIAL_CNN\PD_PROJECT\Parkinson_25.12\outputs_mobilenetv2")
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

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


def save_training_curves(history_rows, out_dir: Path):
    folds = sorted({r["fold"] for r in history_rows})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for fold in folds:
        rows = [r for r in history_rows if r["fold"] == fold]
        epochs = [r["epoch"] for r in rows]
        axes[0].plot(epochs, [r["train_loss"] for r in rows], label=f"Fold {fold} Train")
        axes[0].plot(epochs, [r["val_loss"] for r in rows], linestyle="--", label=f"Fold {fold} Val")
        axes[1].plot(epochs, [r["val_f1"] for r in rows], label=f"Fold {fold}")
        axes[2].plot(epochs, [r["val_auc"] for r in rows], label=f"Fold {fold}")

    axes[0].set_title("Loss per Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCEWithLogitsLoss")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Validation F1 per Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("Validation ROC-AUC per Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("ROC-AUC")
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(True, alpha=0.3)

    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=200)
    plt.close(fig)


def save_oof_graphs(oof_rows, out_dir: Path):
    targets = np.array([r["label"] for r in oof_rows], dtype=int)
    probs = np.array([r["prob"] for r in oof_rows], dtype=float)
    preds = (probs >= 0.5).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # ROC Curve
    if len(np.unique(targets)) > 1:
        fpr, tpr, _ = roc_curve(targets, probs)
        auc = roc_auc_score(targets, probs)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"OOF ROC-AUC = {auc:.3f}")
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
        axes[0].legend(loc="lower right")
    axes[0].set_title("Out-of-Fold ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(True, alpha=0.3)

    # Confusion Matrix
    cm = confusion_matrix(targets, preds, labels=[0, 1])
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_title("Out-of-Fold Confusion Matrix (thr=0.5)")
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
    fig.savefig(out_dir / "oof_roc_and_cm.png", dpi=200)
    plt.close(fig)


def save_fold_metrics_bar(fold_summaries, out_dir: Path):
    metrics_keys = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc"]
    means = [float(np.nanmean([m[k] for m in fold_summaries])) for k in metrics_keys]
    stds = [float(np.nanstd([m[k] for m in fold_summaries])) for k in metrics_keys]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(metrics_keys))
    ax.bar(x, means, yerr=stds, capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Acc", "Prec", "Sens", "Spec", "F1", "AUC"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("MobileNetV2 Multimodal 5-Fold CV (Mean ± SD)")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "fold_metrics_bar.png", dpi=200)
    plt.close(fig)


def main():
    seed_everything(42)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Output dir: {OUTPUT_DIR}")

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

    y = np.array([r["label"] for r in records])
    groups = np.array([r["subject_id"] for r in records])

    n_splits = min(5, max(2, int(np.bincount(y).min())))
    sgkf = StratifiedGroupKFold(n_splits=n_splits)

    pos_weight = torch.tensor([npd_count / max(1, pd_count)], device=device)
    epochs = 100

    history_rows = []
    fold_summaries = []
    oof_rows = []

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(records, y, groups), start=1):
        tr_recs = [records[i] for i in tr_idx]
        va_recs = [records[i] for i in va_idx]

        tr_ds = SubjectMultimodalDataset(tr_recs, train_tf, max_mri=16, max_dat=8, is_train=True)
        va_ds = SubjectMultimodalDataset(va_recs, val_tf, max_mri=16, max_dat=8, is_train=False)

        tr_loader = DataLoader(tr_ds, batch_size=4, shuffle=True, num_workers=0)
        va_loader = DataLoader(va_ds, batch_size=4, shuffle=False, num_workers=0)

        model = MultimodalMobileNetV2Net(emb_dim=256, dropout=0.3, pretrained=True).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best_f1 = -1.0
        best_state = None
        best_probs, best_targets, best_sids = None, None, None

        for epoch in range(1, epochs + 1):
            model.train()
            tr_losses = []
            for batch in tr_loader:
                optimizer.zero_grad()
                logits = model(
                    batch["mri"].to(device), batch["mri_mask"].to(device), batch["has_mri"].to(device),
                    batch["dat"].to(device), batch["dat_mask"].to(device), batch["has_dat"].to(device),
                )
                loss = criterion(logits, batch["label"].to(device))
                loss.backward()
                optimizer.step()
                tr_losses.append(float(loss.item()))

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
            ep_metrics = compute_binary_metrics(targets, probs)

            history_rows.append({
                "fold": fold,
                "epoch": epoch,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_acc": ep_metrics["accuracy"],
                "val_f1": ep_metrics["f1"],
                "val_auc": ep_metrics["roc_auc"],
            })

            print(
                f"Fold {fold} | Epoch {epoch:02d}/{epochs:02d} | "
                f"TrainLoss={tr_loss:.4f} | ValLoss={va_loss:.4f} | "
                f"ValAcc={ep_metrics['accuracy']:.3f} | ValF1={ep_metrics['f1']:.3f} | "
                f"ValAUC={ep_metrics['roc_auc']:.3f}"
            )

            if ep_metrics["f1"] >= best_f1:
                best_f1 = ep_metrics["f1"]
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                best_probs, best_targets, best_sids = probs, targets, sids

        if best_state is not None:
            torch.save(best_state, OUTPUT_DIR / f"mobilenetv2_fold{fold}_best.pt")

        fold_m = compute_binary_metrics(best_targets, best_probs)
        fold_m["fold"] = fold
        fold_summaries.append(fold_m)

        for sid, t, p in zip(best_sids, best_targets, best_probs):
            oof_rows.append({
                "fold": fold,
                "subject_id": sid,
                "label": int(t),
                "prob": float(p),
                "pred": int(p >= 0.5),
            })

        print(
            f"[BEST Fold {fold}] Acc={fold_m['accuracy']:.3f} | Prec={fold_m['precision']:.3f} | "
            f"Sens={fold_m['recall_sensitivity']:.3f} | Spec={fold_m['specificity']:.3f} | "
            f"F1={fold_m['f1']:.3f} | AUC={fold_m['roc_auc']:.3f} | PR-AUC={fold_m['pr_auc']:.3f}"
        )

    # Save epoch history CSV
    with open(OUTPUT_DIR / "epoch_history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["fold", "epoch", "train_loss", "val_loss", "val_acc", "val_f1", "val_auc"]
        )
        writer.writeheader()
        writer.writerows(history_rows)

    # Save per-fold metrics CSV
    fold_fields = [
        "fold", "accuracy", "precision", "recall_sensitivity", "specificity",
        "f1", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp",
    ]
    with open(OUTPUT_DIR / "fold_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fold_fields)
        writer.writeheader()
        writer.writerows(fold_summaries)

    # Save OOF predictions CSV
    with open(OUTPUT_DIR / "oof_predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["fold", "subject_id", "label", "prob", "pred"])
        writer.writeheader()
        writer.writerows(oof_rows)

    oof_metrics = compute_binary_metrics(
        [r["label"] for r in oof_rows],
        [r["prob"] for r in oof_rows],
    )
    mean_summary = {
        k: float(np.nanmean([m[k] for m in fold_summaries]))
        for k in ["accuracy", "precision", "recall_sensitivity", "specificity", "f1", "roc_auc", "pr_auc"]
    }
    report = {
        "backbone": "MobileNetV2",
        "n_subjects": len(records),
        "n_folds": n_splits,
        "mean_fold_metrics": mean_summary,
        "oof_metrics": oof_metrics,
    }
    with open(OUTPUT_DIR / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_training_curves(history_rows, OUTPUT_DIR)
    save_oof_graphs(oof_rows, OUTPUT_DIR)
    save_fold_metrics_bar(fold_summaries, OUTPUT_DIR)

    print("\n=== Mean Fold CV (MobileNetV2) ===")
    print(json.dumps(mean_summary, indent=2))
    print("\n=== Pooled OOF Metrics (MobileNetV2) ===")
    print(json.dumps(oof_metrics, indent=2))
    print(f"\nSaved metrics, checkpoints, and graphs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()