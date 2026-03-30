import argparse
import os
import warnings
from typing import Optional, Tuple

import clip
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

warnings.filterwarnings("ignore")

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR = os.path.join(DATA_DIR, "checkpoints")

GENOMICS_CSV = "tcga-kirc/tcga_kirc_imaging_raw_and_genomics.csv"
USC_CSV = "tcga-kirc/imaging/metadata_usc.csv"
RAD2D_CSV = "tcga-kirc/imaging/metadata_2D_radiomics.csv"
RAD3D_CSV = "tcga-kirc/imaging/metadata_3D_radiomics.csv"

RADIOMIC_PREFIX = "original_"
CLINICAL_COLS = [
    "tumor_side", "slice_with_most_tumor", "number_of_tumor_pixels_in_best_slice",
    "Number of Images Original", "Number of Images Standardized",
    "slice_with_most_mask_2", "number_of_2_mask_pixels_in_best_slice",
]
GENOMIC_COLS = ["BAP1_mutation", "BAP1_cnv_deletion"]
LABEL_COL = "BAP1_genomic_alteration_present"


def load_and_merge(mode: str = "2d") -> pd.DataFrame:
    gen = pd.read_csv(GENOMICS_CSV)
    rad = pd.read_csv(RAD2D_CSV if mode == "2d" else RAD3D_CSV)
    
    rad_feat_cols = ["caseID"] + [c for c in rad.columns if c.startswith(RADIOMIC_PREFIX)]
    df = gen.merge(rad[rad_feat_cols], on="caseID", how="left")

    usc = pd.read_csv(USC_CSV)
    usc_only = [c for c in usc.columns if c not in df.columns]
    if usc_only:
        df = df.merge(usc[["caseID"] + usc_only], on="caseID", how="left")

    df["tumor_side"] = df["tumor_side"].map({"kidney_left": 0.0, "kidney_right": 1.0}).fillna(0.5)
    for col in GENOMIC_COLS:
        df[col] = df[col].fillna(0.0)

    radiomic_cols = [c for c in df.columns if c.startswith(RADIOMIC_PREFIX)]
    nan_frac = df[radiomic_cols].isna().mean(axis=1)
    before = len(df)
    df = df[nan_frac < 0.5].reset_index(drop=True)
    if len(df) < before:
        print(f"  [INFO] Dropped {before - len(df)} rows with >50% missing radiomic features")

    df[radiomic_cols] = df[radiomic_cols].fillna(df[radiomic_cols].median())
    print(f"  Dataset: {len(df)} cases | BAP1+ : {df[LABEL_COL].sum()} | BAP1- : {(df[LABEL_COL]==0).sum()}")
    return df


class RadiogenomicsDataset(Dataset):
    def __init__(
        self, df: pd.DataFrame, radiomic_cols: list,
        rad_scaler: Optional[StandardScaler] = None,
        clin_scaler: Optional[StandardScaler] = None, fit_scalers: bool = False,
    ):
        self.labels = torch.tensor(df[LABEL_COL].values, dtype=torch.long)
        rad_vals = df[radiomic_cols].values.astype(np.float32)
        clin_vals = df[CLINICAL_COLS].values.astype(np.float32)

        self.rad_scaler = StandardScaler().fit(rad_vals) if fit_scalers else rad_scaler
        self.clin_scaler = StandardScaler().fit(clin_vals) if fit_scalers else clin_scaler

        self.radiomics = torch.tensor(self.rad_scaler.transform(rad_vals), dtype=torch.float32)
        self.clinical = torch.tensor(self.clin_scaler.transform(clin_vals), dtype=torch.float32)
        self.genomics = torch.tensor(df[GENOMIC_COLS].values.astype(np.float32), dtype=torch.float32)
        self.nifti_paths = df["Image"].values if "Image" in df.columns else None

    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        return self.radiomics[idx], self.genomics[idx], self.clinical[idx], self.labels[idx]


def mlp_block(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.3) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim),
    )


class RadiomicsEncoder(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int = 128):
        super().__init__()
        self.net = mlp_block(in_dim, 256, embed_dim)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=1)


class GenomicsEncoder(nn.Module):
    def __init__(self, in_dim: int = 2, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, embed_dim), nn.LayerNorm(embed_dim),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=1)


class ClinicalEncoder(nn.Module):
    def __init__(self, in_dim: int = 7, embed_dim: int = 128):
        super().__init__()
        self.net = mlp_block(in_dim, 64, embed_dim, dropout=0.2)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=1)


class VolumeChannelProjector(nn.Module):
    """Learned 3->64 channel projection. Warm-started from CLIP patch embedding."""
    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor: return self.proj(x)
    def init_from_clip(self, clip_model):
        w = clip_model.visual.conv1.weight.data.mean(dim=[2, 3])[:64, :].unsqueeze(-1).unsqueeze(-1)
        self.proj[0].weight.data.copy_(w)
        print("  [✓] VolumeChannelProjector warm-started from CLIP patch embedding")


class CRGPModel(nn.Module):
    """Contrastive radiogenomics pre-training model, fine-tuned from CLIP."""
    def __init__(self, radiomic_dim: int, genomic_dim: int = 2, clinical_dim: int = 7,
                 embed_dim: int = 128, clip_model_name: str = "ViT-B/32", freeze_clip: bool = True):
        super().__init__()
        self.embed_dim = embed_dim
        print(f"  loading pretrained CLIP ({clip_model_name})...")
        self.clip_model, self.clip_preprocess = clip.load(clip_model_name, device="cpu")
        self.clip_visual = self.clip_model.visual

        if freeze_clip:
            for param in self.clip_visual.parameters(): param.requires_grad = False
            print("  CLIP backbone frozen -- only volume projector and downstream heads will train")
        else: print("  CLIP backbone unfrozen -- full fine-tune")

        self.volume_projector = VolumeChannelProjector(3, 64)
        self.volume_projector.init_from_clip(self.clip_model)
        self.clip_proj = nn.Sequential(nn.Linear(self.clip_visual.output_dim, embed_dim), nn.LayerNorm(embed_dim))

        self.radiomic_encoder = RadiomicsEncoder(radiomic_dim, embed_dim)
        self.genomic_encoder  = GenomicsEncoder(genomic_dim, embed_dim)
        self.clinical_encoder = ClinicalEncoder(clinical_dim, embed_dim)

        self.log_temp = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 3, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    @property
    def temperature(self) -> torch.Tensor: return self.log_temp.exp().clamp(max=100)

    def encode_volume(self, images: torch.Tensor) -> torch.Tensor:
        projected = self.volume_projector(images)
        projected_3ch = F.interpolate(projected[:, :3], size=(224, 224), mode="bilinear", align_corners=False)
        clip_feats = self.clip_visual(projected_3ch).float()
        return F.normalize(self.clip_proj(clip_feats), p=2, dim=1)

    def encode(self, rad, gen, clin) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.radiomic_encoder(rad), self.genomic_encoder(gen), self.clinical_encoder(clin)

    def forward(self, rad, gen, clin, images=None):
        rad_emb, gen_emb, clin_emb = self.encode(rad, gen, clin)
        img_emb = self.encode_volume(images) if images is not None else None
        fused = torch.cat([rad_emb, gen_emb, clin_emb], dim=1)
        return rad_emb, gen_emb, clin_emb, self.classifier(fused), img_emb


def infonce_loss(emb_a: torch.Tensor, emb_b: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
    logits = emb_a @ emb_b.t() * temp
    targets = torch.arange(logits.size(0), device=logits.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets)) / 2


def crgp_loss(rad_emb, gen_emb, clin_emb, logits, labels, temperature, class_weights, lambda_contrastive=0.5, img_emb=None):
    l_rad_gen = infonce_loss(rad_emb, gen_emb, temperature)
    l_rad_clin = infonce_loss(rad_emb, clin_emb, temperature)
    l_gen_clin = infonce_loss(gen_emb, clin_emb, temperature)
    l_contrastive = (l_rad_gen + 0.5 * l_rad_clin + 0.5 * l_gen_clin) / 2

    if img_emb is not None:
        l_contrastive = (l_contrastive + 0.5 * infonce_loss(img_emb, gen_emb, temperature)) / 1.5

    l_cls = F.cross_entropy(logits, labels, weight=class_weights)
    total = lambda_contrastive * l_contrastive + (1 - lambda_contrastive) * l_cls
    return total, {"total": total.item(), "contrastive": l_contrastive.item(), "cls": l_cls.item()}


def make_weighted_sampler(labels: torch.Tensor) -> WeightedRandomSampler:
    weights = 1.0 / torch.bincount(labels).float()
    return WeightedRandomSampler(weights[labels], len(labels))


def train_epoch(model, loader, optimizer, device, class_weights, lambda_c) -> dict:
    model.train()
    totals = {"total": 0.0, "contrastive": 0.0, "cls": 0.0}
    correct, total = 0, 0

    for batch in loader:
        rad, gen, clin, labels = [x.to(device) for x in batch[:4]]
        images = batch[4].to(device) if len(batch) > 4 else None

        rad_emb, gen_emb, clin_emb, logits, img_emb = model(rad, gen, clin, images)
        loss, breakdown = crgp_loss(rad_emb, gen_emb, clin_emb, logits, labels, model.temperature, class_weights, lambda_c, img_emb)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        for k in totals: totals[k] += breakdown[k]
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return {k: v / len(loader) for k, v in totals.items()} | {"acc": 100 * correct / total}


@torch.no_grad()
def evaluate(model, loader, device, class_weights) -> dict:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for batch in loader:
        rad, gen, clin, labels = [x.to(device) if i < 3 else x for i, x in enumerate(batch[:4])]
        images = batch[4].to(device) if len(batch) > 4 else None
        _, _, _, logits, _ = model(rad, gen, clin, images)
        
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(F.softmax(logits, dim=1)[:, 1].cpu().numpy())

    all_preds, all_labels, all_probs = map(np.array, (all_preds, all_labels, all_probs))
    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    return {"preds": all_preds, "labels": all_labels, "probs": all_probs, "auc": auc, "acc": 100 * (all_preds == all_labels).mean()}


def save_checkpoint(model, optimizer, epoch, history, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"epoch": epoch, "model_state": model.state_dict(), "opt_state": optimizer.state_dict(), "history": history}, path)
    print(f"  [✓] Checkpoint → {path}")


def load_checkpoint(model, path, optimizer=None, device=torch.device("cpu")):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "opt_state" in ckpt: optimizer.load_state_dict(ckpt["opt_state"])
    print(f"  [✓] Loaded checkpoint from {path} (epoch {ckpt['epoch']})")
    return ckpt.get("history", {})


def plot_training_curves(history: dict, save_path: str = "crgp_training_curves.png"):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].plot(history["train_total"], label="Train", marker="o"); axes[0].plot(history["val_total"], label="Val", marker="s")
    axes[0].set_title("Total Loss"); axes[0].legend()
    axes[1].plot(history["train_contrastive"], label="Train", marker="o", color="orange"); axes[1].set_title("InfoNCE Loss")
    axes[2].plot(history["train_cls"], label="Train", marker="o", color="green"); axes[2].plot(history["val_cls"], label="Val", marker="s", color="lime")
    axes[2].set_title("Classification Loss"); axes[2].legend()
    axes[3].plot(history["train_acc"], label="Train", marker="o", color="purple"); axes[3].plot(history["val_acc"], label="Val", marker="s", color="violet")
    axes[3].set_title("Accuracy (%)"); axes[3].legend()

    for ax in axes: ax.set_xlabel("Epoch")
    plt.suptitle("CRGP Training — TCGA-KIRC", fontweight="bold"); plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()
    print(f"  [✓] Training curves → {save_path}")


def plot_confusion_and_roc(results: dict, save_path: str = "crgp_eval.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(confusion_matrix(results["labels"], results["preds"]), annot=True, fmt="d", cmap="Blues", ax=axes[0], xticklabels=["BAP1-wt", "BAP1-alt"], yticklabels=["BAP1-wt", "BAP1-alt"])
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual"); axes[0].set_title(f'Confusion Matrix (Acc: {results["acc"]:.1f}%)')
    
    fpr, tpr, _ = roc_curve(results["labels"], results["probs"])
    axes[1].plot(fpr, tpr, lw=2, label=f'AUC = {results["auc"]:.3f}'); axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR"); axes[1].set_title("ROC Curve — BAP1 Alteration"); axes[1].legend(loc="lower right")

    plt.suptitle("CRGP Evaluation — TCGA-KIRC", fontweight="bold"); plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()
    print(f"  [✓] Evaluation plots → {save_path}")


def plot_embedding_similarity(model, dataset, device, save_path="crgp_embeddings.png"):
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        rad, gen, clin, labels = batch[:4]
        rad_emb, gen_emb, _, _, _ = model(rad.to(device), gen.to(device), clin.to(device))

    sim = (rad_emb @ gen_emb.t()).cpu().numpy()
    order = np.argsort(labels.numpy()); sim = sim[order][:, order]
    n_pos = labels.sum().item()

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(sim, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Cosine similarity")
    ax.axhline(len(order) - n_pos - 0.5, color="yellow", lw=1.5, ls="--"); ax.axvline(len(order) - n_pos - 0.5, color="yellow", lw=1.5, ls="--")
    ax.set_title("Radiomics ↔ Genomics Similarity"); ax.set_xlabel("Cases"); ax.set_ylabel("Cases")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()
    print(f"  [✓] Embedding similarity → {save_path}")


def plot_pca_latents(model, dataset, device, save_path="crgp_pca_latents.png", n_components=2):
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        rad, gen, clin, labels = batch[:4]
        rad_emb, gen_emb, clin_emb, _, _ = model(rad.to(device), gen.to(device), clin.to(device))

    rad_np, gen_np, clin_np, labels_np = rad_emb.cpu().numpy(), gen_emb.cpu().numpy(), clin_emb.cpu().numpy(), labels.numpy()
    all_embs = np.concatenate([rad_np, gen_np, clin_np], axis=0)
    pca = PCA(n_components=n_components)
    all_2d = pca.fit_transform(all_embs)
    N = len(labels_np)
    rad_2d, gen_2d, clin_2d = all_2d[:N], all_2d[N:2*N], all_2d[2*N:]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    modalities = [("Radiomics", rad_2d, "#4E79A7"), ("Genomics", gen_2d, "#F28E2B"), ("Clinical", clin_2d, "#59A14F")]
    wt_mask, alt_mask = labels_np == 0, labels_np == 1

    for ax, (name, emb, color) in zip(axes, modalities):
        ax.scatter(emb[wt_mask, 0], emb[wt_mask, 1], c="#aab0bb", s=35, alpha=0.7, edgecolors="white", lw=0.4, label="BAP1-wt", zorder=2)
        ax.scatter(emb[alt_mask, 0], emb[alt_mask, 1], c=color, s=50, alpha=0.9, edgecolors="white", lw=0.4, label="BAP1-alt", zorder=3)
        ax.set_title(name, fontweight="bold"); ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.legend(loc="upper right"); ax.grid(alpha=0.2)

    plt.suptitle("PCA of Latent Embeddings", y=1.01); plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.show()
    print(f"  [✓] PCA plot → {save_path}")
    return pca


def plot_pca_cross_modal_overlay(model, dataset, device, save_path="crgp_pca_overlay.png"):
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        rad, gen, clin, labels = batch[:4]
        rad_emb, gen_emb, clin_emb, _, _ = model(rad.to(device), gen.to(device), clin.to(device))

    all_embs = np.concatenate([rad_emb.cpu().numpy(), gen_emb.cpu().numpy(), clin_emb.cpu().numpy()], axis=0)
    pca = PCA(n_components=2).fit(all_embs)
    all_2d = pca.transform(all_embs)
    labels_np, N = labels.numpy(), len(labels)
    rad_2d, gen_2d, clin_2d = all_2d[:N], all_2d[N:2*N], all_2d[2*N:]

    fig, ax = plt.subplots(figsize=(9, 7))
    wt_idx, alt_idx = np.where(labels_np == 0)[0], np.where(labels_np == 1)[0]

    for i in wt_idx: ax.plot(*np.stack([rad_2d[i], gen_2d[i], clin_2d[i]]).T, c="#cccccc", lw=0.6, alpha=0.5, zorder=1)
    for i in alt_idx: ax.plot(*np.stack([rad_2d[i], gen_2d[i], clin_2d[i]]).T, c="#e08060", lw=1.0, alpha=0.6, zorder=2)

    for emb, marker, color, lbl in [(rad_2d, "o", "#4E79A7", "Radiomics"), (gen_2d, "s", "#F28E2B", "Genomics"), (clin_2d, "^", "#59A14F", "Clinical")]:
        ax.scatter(emb[wt_idx, 0], emb[wt_idx, 1], marker=marker, c=color, s=30, alpha=0.6, edgecolors="white", lw=0.3, zorder=3)
        ax.scatter(emb[alt_idx, 0], emb[alt_idx, 1], marker=marker, c=color, s=55, alpha=0.95, edgecolors="black", lw=0.5, label=lbl, zorder=4)

    legend_elements = [mpatches.Patch(color=c, label=l) for c, l in zip(["#4E79A7", "#F28E2B", "#59A14F"], ["Radiomics", "Genomics", "Clinical"])]
    legend_elements += [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=7, label=l) for c, l in zip(["#555", "#e08060"], ["BAP1-wt (gray lines)", "BAP1-alt (orange lines)"])]
    
    ax.legend(handles=legend_elements, loc="upper right", framealpha=0.8); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("Cross-modal alignment in PCA space"); ax.grid(alpha=0.2)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.show()
    print(f"  [✓] Cross-modal overlay → {save_path}")


def main(args):
    DEVICE, EMBED_DIM, EPOCHS, LR, BATCH_SIZE, LAMBDA_C, K_FOLDS, MODE = torch.device("cuda" if torch.cuda.is_available() else "cpu"), 128, args.epochs, 1e-3, 32, 0.4, 5, args.mode
    print(f"\n{'='*60}\n  CRGP — TCGA-KIRC  |  device: {DEVICE}  |  mode: {MODE.upper()}\n{'='*60}\nLoading CSVs...")

    df = load_and_merge(mode=MODE)
    radiomic_cols = [c for c in df.columns if c.startswith(RADIOMIC_PREFIX)]
    
    labels_np = df[LABEL_COL].values
    pos_weight = (labels_np == 0).sum() / max((labels_np == 1).sum(), 1)
    class_weights = torch.tensor([1.0, float(pos_weight)], device=DEVICE)

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, labels_np), 1):
        print(f"{'─'*60}\n  FOLD {fold}/{K_FOLDS}  |  train={len(train_idx)}  val={len(val_idx)}\n{'─'*60}")
        train_ds = RadiogenomicsDataset(df.iloc[train_idx].reset_index(drop=True), radiomic_cols, fit_scalers=True)
        val_ds = RadiogenomicsDataset(df.iloc[val_idx].reset_index(drop=True), radiomic_cols, rad_scaler=train_ds.rad_scaler, clin_scaler=train_ds.clin_scaler, fit_scalers=False)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=make_weighted_sampler(train_ds.labels))
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        model = CRGPModel(len(radiomic_cols), len(GENOMIC_COLS), len(CLINICAL_COLS), EMBED_DIM, args.clip_model, args.freeze_clip).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        if args.ckpt and fold == 1 and os.path.exists(args.ckpt): load_checkpoint(model, args.ckpt, optimizer, DEVICE)
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        history = {k: [] for k in ["train_total", "train_contrastive", "train_cls", "train_acc", "val_total", "val_cls", "val_acc", "val_auc"]}
        best_auc, best_state, ckpt_path = 0.0, None, os.path.join(CKPT_DIR, f"crgp_fold{fold}_{MODE}.pt")

        for epoch in range(1, EPOCHS + 1):
            t_met = train_epoch(model, train_loader, optimizer, DEVICE, class_weights, LAMBDA_C)
            v_res = evaluate(model, val_loader, DEVICE, class_weights)

            model.eval()
            v_met = {"total": 0.0, "cls": 0.0}
            with torch.no_grad():
                for batch in DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False):
                    rad, gen, clin, lbl = [x.to(DEVICE) for x in batch[:4]]
                    images = batch[4].to(DEVICE) if len(batch) > 4 else None
                    r_e, g_e, c_e, lgts, img_e = model(rad, gen, clin, images)
                    _, bd = crgp_loss(r_e, g_e, c_e, lgts, lbl, model.temperature, class_weights, LAMBDA_C, img_e)
                    for k in v_met: v_met[k] += bd[k]
            v_met = {k: v / len(val_loader) for k, v in v_met.items()}
            scheduler.step()

            for k, v in zip(history.keys(), [t_met["total"], t_met["contrastive"], t_met["cls"], t_met["acc"], v_met["total"], v_met["cls"], v_res["acc"], v_res["auc"]]):
                history[k].append(v)

            print(f"  Epoch {epoch:02d}/{EPOCHS} | L_tr: {t_met['total']:.4f} (NCE {t_met['contrastive']:.4f} CE {t_met['cls']:.4f}) | Acc_tr: {t_met['acc']:.1f}% | AUC_val: {v_res['auc']:.3f} | τ: {model.temperature.item():.3f}")

            if v_res["auc"] > best_auc:
                best_auc, best_state = v_res["auc"], {k: v.clone() for k, v in model.state_dict().items()}
                save_checkpoint(model, optimizer, epoch, history, ckpt_path)

        if best_state: model.load_state_dict(best_state)
        final = evaluate(model, val_loader, DEVICE, class_weights)
        fold_results.append(final)
        print(f"\n  Fold {fold} Final: AUC={final['auc']:.3f}  Acc={final['acc']:.1f}%\n" + classification_report(final["labels"], final["preds"], target_names=["BAP1-wt", "BAP1-alt"], zero_division=0))

        if fold == 1:
            plot_training_curves(history, f"crgp_training_fold1_{MODE}.png")
            plot_confusion_and_roc(final, f"crgp_eval_fold1_{MODE}.png")
            plot_embedding_similarity(model, val_ds, DEVICE, f"crgp_embeddings_fold1_{MODE}.png")
            plot_pca_latents(model, val_ds, DEVICE, f"crgp_pca_fold1_{MODE}.png")
            plot_pca_cross_modal_overlay(model, val_ds, DEVICE, f"crgp_pca_overlay_fold1_{MODE}.png")

    print(f"\n{'='*60}\n  CROSS-VALIDATION SUMMARY  ({K_FOLDS}-fold, {MODE.upper()})\n{'='*60}")
    aucs, accs = [r["auc"] for r in fold_results], [r["acc"] for r in fold_results]
    print(f"  AUC : {np.mean(aucs):.3f} ± {np.std(aucs):.3f}\n  Acc : {np.mean(accs):.1f}% ± {np.std(accs):.1f}%\n{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CRGP")
    parser.add_argument("--mode", default="2d", choices=["2d", "3d"])
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--ckpt", default=None, type=str)
    parser.add_argument("--clip_model", default="ViT-B/32", type=str)
    parser.add_argument("--freeze_clip", action="store_true", default=True)
    main(parser.parse_args())