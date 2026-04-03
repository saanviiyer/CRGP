import argparse
import os
import warnings
from typing import Optional, Tuple

import clip
import nibabel as nib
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
USC_CSV      = "tcga-kirc/imaging/metadata_usc.csv"
RAD2D_CSV    = "tcga-kirc/imaging/metadata_2D_radiomics.csv"
RAD3D_CSV    = "tcga-kirc/imaging/metadata_3D_radiomics.csv"

RADIOMIC_PREFIX = "original_"
CLINICAL_COLS = [
    "tumor_side", "slice_with_most_tumor", "number_of_tumor_pixels_in_best_slice",
    "Number of Images Original", "Number of Images Standardized",
    "slice_with_most_mask_2", "number_of_2_mask_pixels_in_best_slice",
]
GENOMIC_COLS = ["BAP1_mutation", "BAP1_cnv_deletion"]
LABEL_COL    = "BAP1_genomic_alteration_present"

CLIP_SPATIAL = 224   # CLIP ViT-B/32 expects 224×224


# ── Data loading ───────────────────────────────────────────────────────────────

def load_and_merge(mode: str = "2d") -> pd.DataFrame:
    gen = pd.read_csv(GENOMICS_CSV)
    rad = pd.read_csv(RAD2D_CSV if mode == "2d" else RAD3D_CSV)

    rad_feat_cols = ["caseID"] + [c for c in rad.columns if c.startswith(RADIOMIC_PREFIX)]
    df = gen.merge(rad[rad_feat_cols], on="caseID", how="left")

    usc      = pd.read_csv(USC_CSV)
    usc_only = [c for c in usc.columns if c not in df.columns]
    if usc_only:
        df = df.merge(usc[["caseID"] + usc_only], on="caseID", how="left")

    df["tumor_side"] = df["tumor_side"].map(
        {"kidney_left": 0.0, "kidney_right": 1.0}
    ).fillna(0.5)
    for col in GENOMIC_COLS:
        df[col] = df[col].fillna(0.0)

    radiomic_cols = [c for c in df.columns if c.startswith(RADIOMIC_PREFIX)]
    nan_frac      = df[radiomic_cols].isna().mean(axis=1)
    before        = len(df)
    df            = df[nan_frac < 0.5].reset_index(drop=True)
    if len(df) < before:
        print(f"  [INFO] Dropped {before - len(df)} rows with >50% missing radiomic features")

    df[radiomic_cols] = df[radiomic_cols].fillna(df[radiomic_cols].median())
    print(f"  Dataset: {len(df)} cases | BAP1+: {df[LABEL_COL].sum()} | BAP1-: {(df[LABEL_COL]==0).sum()}")
    return df


# ── Slice extraction ───────────────────────────────────────────────────────────

def extract_quasi_rgb(nifti_path: str, best_slice_idx: int,
                      spatial: int = CLIP_SPATIAL) -> torch.Tensor:
    """
    Load a [W, H, depth] NIfTI volume and extract 3 consecutive slices
    centred on best_slice_idx → (3, spatial, spatial) quasi-RGB tensor.

    Steps
    -----
    1. Load NIfTI → numpy [W, H, depth]
    2. Clamp best_slice_idx to [1, depth-2] so neighbours always exist
    3. Extract slices depth-1, depth, depth+1  →  [3, W, H]
    4. Per-slice min-max normalise to [0, 1]
    5. Resize each slice to (spatial, spatial) via bilinear interpolation
    """
    vol  = nib.load(nifti_path).get_fdata().astype(np.float32)  # [W, H, depth]
    D    = vol.shape[2]
    idx  = int(np.clip(best_slice_idx, 1, D - 2))

    # three slices → [3, W, H]
    slices = np.stack([vol[:, :, idx - 1],
                       vol[:, :, idx],
                       vol[:, :, idx + 1]], axis=0)

    # per-slice min-max normalisation
    for i in range(3):
        lo, hi = slices[i].min(), slices[i].max()
        slices[i] = (slices[i] - lo) / (hi - lo + 1e-8)

    t = torch.tensor(slices).unsqueeze(0)                        # [1, 3, W, H]
    t = F.interpolate(t, size=(spatial, spatial),
                      mode="bilinear", align_corners=False)       # [1, 3, S, S]
    return t.squeeze(0)                                           # [3, S, S]


# ── Dataset ────────────────────────────────────────────────────────────────────

class RadiogenomicsDataset(Dataset):
    def __init__(
        self, df: pd.DataFrame, radiomic_cols: list,
        rad_scaler:  Optional[StandardScaler] = None,
        clin_scaler: Optional[StandardScaler] = None,
        fit_scalers: bool = False,
    ):
        self.df     = df.reset_index(drop=True)
        self.labels = torch.tensor(df[LABEL_COL].values, dtype=torch.long)

        rad_vals  = df[radiomic_cols].values.astype(np.float32)
        clin_vals = df[CLINICAL_COLS].values.astype(np.float32)

        self.rad_scaler  = StandardScaler().fit(rad_vals)  if fit_scalers else rad_scaler
        self.clin_scaler = StandardScaler().fit(clin_vals) if fit_scalers else clin_scaler

        self.radiomics = torch.tensor(self.rad_scaler.transform(rad_vals),   dtype=torch.float32)
        self.clinical  = torch.tensor(self.clin_scaler.transform(clin_vals), dtype=torch.float32)
        self.genomics  = torch.tensor(df[GENOMIC_COLS].values.astype(np.float32), dtype=torch.float32)

        # NIfTI paths — None when the "Image" column is absent
        self.nifti_paths = df["Image"].values if "Image" in df.columns else None

        # best slice index lives in CLINICAL_COLS[1] = "slice_with_most_tumor"
        self.best_slices = df["slice_with_most_tumor"].fillna(0).astype(int).values

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        rad   = self.radiomics[idx]
        gen   = self.genomics[idx]
        clin  = self.clinical[idx]
        label = self.labels[idx]

        # ── quasi-RGB slice tensor ────────────────────────────────────────────
        quasi_rgb = torch.zeros(3, CLIP_SPATIAL, CLIP_SPATIAL)   # fallback zeros
        if self.nifti_paths is not None:
            path = self.nifti_paths[idx]
            if path and os.path.exists(str(path)):
                try:
                    quasi_rgb = extract_quasi_rgb(path, self.best_slices[idx])
                except Exception as e:
                    print(f"  [WARN] slice load failed for {path}: {e}")

        return rad, gen, clin, label, quasi_rgb


# ── MLP helper ─────────────────────────────────────────────────────────────────

def mlp_block(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.3) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim),
    )


# ── Tabular encoders ───────────────────────────────────────────────────────────

class RadiomicsEncoder(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int = 128):
        super().__init__()
        self.net = mlp_block(in_dim, 256, embed_dim)
    def forward(self, x): return F.normalize(self.net(x), p=2, dim=1)


class GenomicsEncoder(nn.Module):
    def __init__(self, in_dim: int = 2, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),  nn.LayerNorm(64),  nn.GELU(),
            nn.Linear(64, 128),     nn.LayerNorm(128),  nn.GELU(),
            nn.Linear(128, embed_dim), nn.LayerNorm(embed_dim),
        )
    def forward(self, x): return F.normalize(self.net(x), p=2, dim=1)


class ClinicalEncoder(nn.Module):
    def __init__(self, in_dim: int = 7, embed_dim: int = 128):
        super().__init__()
        self.net = mlp_block(in_dim, 64, embed_dim, dropout=0.2)
    def forward(self, x): return F.normalize(self.net(x), p=2, dim=1)


# ── Volume encoder ─────────────────────────────────────────────────────────────

class VolumeChannelProjector(nn.Module):
    """
    Learned 3→64 channel projection warm-started from CLIP's patch embedding.

    Receives the quasi-RGB tensor (3, 224, 224) — three consecutive CT slices
    treated as R/G/B channels — and projects to 64 channels so the full CLIP
    patch-embedding space is explored before we hand back 3 channels to the
    frozen ViT backbone.

    Architecture
    ------------
    Conv2d(3→64, k=1)   pointwise — channel mixing, no spatial change
    BatchNorm2d + GELU
    Conv2d(64→64, k=1)  pointwise — refine
    BatchNorm2d

    The first conv is warm-started: we copy the first 64 output filters of
    CLIP's conv1 (patch projection), collapsed across the 32×32 patch kernel
    via mean-pooling to a 1×1 kernel. This gives the projector a head-start
    on CT-relevant low-level filters rather than random initialisation.

    After projection we select channels [:3] to feed back into the frozen
    2D CLIP ViT, keeping CLIP's expected input shape.  The 64-channel
    intermediate representation is what gets fine-tuned to CT/BAP1 data.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)   # (B, 64, H, W)

    def init_from_clip(self, clip_model):
        """
        Copy the first 64 filters of CLIP's conv1 weight
        (shape: [768, 3, 32, 32]) → collapse patch kernel → (64, 3, 1, 1).
        """
        w = (clip_model.visual.conv1.weight.data   # [768, 3, 32, 32]
             .mean(dim=[2, 3])                      # [768, 3]
             [:64, :]                               # [64,  3]
             .unsqueeze(-1).unsqueeze(-1))           # [64,  3, 1, 1]
        self.proj[0].weight.data.copy_(w)
        print("  [✓] VolumeChannelProjector warm-started from CLIP patch embedding")


# ── Full model ─────────────────────────────────────────────────────────────────

class CRGPModel(nn.Module):
    """
    Contrastive Radiogenomics Pre-training model.

    CT path
    -------
    [W, H, depth] NIfTI
        → extract 3 slices around best-tumor slice  (in Dataset)
        → (3, 224, 224) quasi-RGB tensor
        → VolumeChannelProjector  →  (64, 224, 224)
        → [:3] channels           →  (3,  224, 224)   ← CLIP expects 3-ch input
        → frozen CLIP ViT-B/32    →  (512,)
        → clip_proj Linear        →  (embed_dim,)
        → L2 normalise            →  img_emb

    Tabular paths
    -------------
    radiomics  → RadiomicsEncoder  → (embed_dim,)
    genomics   → GenomicsEncoder   → (embed_dim,)
    clinical   → ClinicalEncoder   → (embed_dim,)

    All four embeddings land in the same unit-sphere space for InfoNCE.
    The classifier fuses the three tabular embeddings (img is contrastive-only).
    """
    def __init__(self, radiomic_dim: int, genomic_dim: int = 2, clinical_dim: int = 7,
                 embed_dim: int = 128, clip_model_name: str = "ViT-B/32",
                 freeze_clip: bool = True):
        super().__init__()
        self.embed_dim = embed_dim

        print(f"  Loading pretrained CLIP ({clip_model_name})...")
        self.clip_model, self.clip_preprocess = clip.load(clip_model_name, device="cpu")
        self.clip_visual = self.clip_model.visual

        if freeze_clip:
            for p in self.clip_visual.parameters():
                p.requires_grad = False
            print("  CLIP backbone frozen — only projector & heads train")
        else:
            print("  CLIP backbone unfrozen — full fine-tune")

        # volume path
        self.volume_projector = VolumeChannelProjector(3, 64)
        self.volume_projector.init_from_clip(self.clip_model)
        self.clip_proj = nn.Sequential(
            nn.Linear(self.clip_visual.output_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # tabular encoders
        self.radiomic_encoder = RadiomicsEncoder(radiomic_dim, embed_dim)
        self.genomic_encoder  = GenomicsEncoder(genomic_dim,  embed_dim)
        self.clinical_encoder = ClinicalEncoder(clinical_dim, embed_dim)

        self.log_temp  = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 3, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(128, 64),            nn.LayerNorm(64),  nn.GELU(), nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temp.exp().clamp(max=100)

    def encode_volume(self, images: torch.Tensor) -> torch.Tensor:
        """
        images : (B, 3, 224, 224)  quasi-RGB CT slices

        1. Project 3→64 channels  (fine-tunable, warm-started from CLIP)
        2. Take first 3 of the 64 projected channels  →  feed frozen CLIP ViT
        3. Project CLIP output to embed_dim, L2-normalise
        """
        proj_64  = self.volume_projector(images)              # (B, 64, 224, 224)
        clip_in  = proj_64[:, :3]                             # (B,  3, 224, 224)
        clip_in  = F.interpolate(clip_in, size=(CLIP_SPATIAL, CLIP_SPATIAL),
                                 mode="bilinear", align_corners=False)
        clip_out = self.clip_visual(clip_in).float()          # (B, 512)
        return F.normalize(self.clip_proj(clip_out), p=2, dim=1)

    def encode_tabular(self, rad, gen, clin):
        return (self.radiomic_encoder(rad),
                self.genomic_encoder(gen),
                self.clinical_encoder(clin))

    def forward(self, rad, gen, clin, images=None):
        rad_emb, gen_emb, clin_emb = self.encode_tabular(rad, gen, clin)
        img_emb = self.encode_volume(images) if images is not None else None
        fused   = torch.cat([rad_emb, gen_emb, clin_emb], dim=1)
        return rad_emb, gen_emb, clin_emb, self.classifier(fused), img_emb


# ── Loss ───────────────────────────────────────────────────────────────────────

def infonce_loss(a: torch.Tensor, b: torch.Tensor, temp: torch.Tensor) -> torch.Tensor:
    logits  = a @ b.t() * temp
    targets = torch.arange(logits.size(0), device=logits.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets)) / 2


def crgp_loss(rad_emb, gen_emb, clin_emb, logits, labels,
              temperature, class_weights, lambda_c=0.5, img_emb=None):
    l_c = (infonce_loss(rad_emb, gen_emb,  temperature) * 1.0 +
           infonce_loss(rad_emb, clin_emb, temperature) * 0.5 +
           infonce_loss(gen_emb, clin_emb, temperature) * 0.5) / 2.0

    if img_emb is not None:
        # image ↔ genomics is the key radiogenomics alignment signal
        l_c = (l_c + 0.5 * infonce_loss(img_emb, gen_emb, temperature)) / 1.5

    l_cls = F.cross_entropy(logits, labels, weight=class_weights)
    total = lambda_c * l_c + (1 - lambda_c) * l_cls
    return total, {"total": total.item(), "contrastive": l_c.item(), "cls": l_cls.item()}


# ── Training helpers ───────────────────────────────────────────────────────────

def make_weighted_sampler(labels: torch.Tensor) -> WeightedRandomSampler:
    weights = 1.0 / torch.bincount(labels).float()
    return WeightedRandomSampler(weights[labels], len(labels))


def train_epoch(model, loader, optimizer, device, class_weights, lambda_c) -> dict:
    model.train()
    totals = {"total": 0.0, "contrastive": 0.0, "cls": 0.0}
    correct, total = 0, 0

    for batch in loader:
        rad, gen, clin, labels, images = [x.to(device) for x in batch]
        # treat all-zero image tensors as missing (no NIfTI available)
        has_img = images.abs().sum(dim=[1, 2, 3]) > 0
        img_in  = images if has_img.any() else None

        rad_emb, gen_emb, clin_emb, logits, img_emb = model(rad, gen, clin, img_in)
        # zero out embeddings for missing-image patients
        if img_emb is not None and not has_img.all():
            img_emb = img_emb.clone()
            img_emb[~has_img] = 0.0

        loss, bd = crgp_loss(rad_emb, gen_emb, clin_emb, logits, labels,
                             model.temperature, class_weights, lambda_c, img_emb)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        for k in totals: totals[k] += bd[k]
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)

    return {k: v / len(loader) for k, v in totals.items()} | {"acc": 100 * correct / total}


@torch.no_grad()
def evaluate(model, loader, device, class_weights) -> dict:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for batch in loader:
        rad, gen, clin, labels, images = batch
        rad, gen, clin = rad.to(device), gen.to(device), clin.to(device)
        has_img = images.abs().sum(dim=[1, 2, 3]) > 0
        img_in  = images.to(device) if has_img.any() else None

        _, _, _, logits, _ = model(rad, gen, clin, img_in)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(F.softmax(logits, dim=1)[:, 1].cpu().numpy())

    preds, labels, probs = map(np.array, (all_preds, all_labels, all_probs))
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0
    return {"preds": preds, "labels": labels, "probs": probs,
            "auc": auc, "acc": 100 * (preds == labels).mean()}


# ── Checkpointing ──────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch, history, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"epoch": epoch, "model_state": model.state_dict(),
                "opt_state": optimizer.state_dict(), "history": history}, path)
    print(f"  [✓] Checkpoint → {path}")


def load_checkpoint(model, path, optimizer=None, device=torch.device("cpu")):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "opt_state" in ckpt:
        optimizer.load_state_dict(ckpt["opt_state"])
    print(f"  [✓] Loaded checkpoint from {path} (epoch {ckpt['epoch']})")
    return ckpt.get("history", {})


# ── Plotting (unchanged) ───────────────────────────────────────────────────────

def plot_training_curves(history: dict, save_path: str = "crgp_training_curves.png"):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].plot(history["train_total"],       label="Train", marker="o")
    axes[0].plot(history["val_total"],         label="Val",   marker="s")
    axes[0].set_title("Total Loss"); axes[0].legend()
    axes[1].plot(history["train_contrastive"], label="Train", marker="o", color="orange")
    axes[1].set_title("InfoNCE Loss")
    axes[2].plot(history["train_cls"],         label="Train", marker="o", color="green")
    axes[2].plot(history["val_cls"],           label="Val",   marker="s", color="lime")
    axes[2].set_title("Classification Loss"); axes[2].legend()
    axes[3].plot(history["train_acc"],         label="Train", marker="o", color="purple")
    axes[3].plot(history["val_acc"],           label="Val",   marker="s", color="violet")
    axes[3].set_title("Accuracy (%)"); axes[3].legend()
    for ax in axes: ax.set_xlabel("Epoch")
    plt.suptitle("CRGP Training — TCGA-KIRC", fontweight="bold")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()
    print(f"  [✓] Training curves → {save_path}")


def plot_confusion_and_roc(results: dict, save_path: str = "crgp_eval.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(confusion_matrix(results["labels"], results["preds"]),
                annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=["BAP1-wt", "BAP1-alt"],
                yticklabels=["BAP1-wt", "BAP1-alt"])
    axes[0].set(xlabel="Predicted", ylabel="Actual",
                title=f'Confusion Matrix (Acc: {results["acc"]:.1f}%)')
    fpr, tpr, _ = roc_curve(results["labels"], results["probs"])
    axes[1].plot(fpr, tpr, lw=2, label=f'AUC = {results["auc"]:.3f}')
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set(xlabel="FPR", ylabel="TPR", title="ROC Curve — BAP1 Alteration")
    axes[1].legend(loc="lower right")
    plt.suptitle("CRGP Evaluation — TCGA-KIRC", fontweight="bold")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()
    print(f"  [✓] Evaluation plots → {save_path}")


def plot_embedding_similarity(model, dataset, device, save_path="crgp_embeddings.png"):
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        rad, gen, clin, labels, images = batch
        rad_emb, gen_emb, _, _, _ = model(rad.to(device), gen.to(device), clin.to(device))
    sim   = (rad_emb @ gen_emb.t()).cpu().numpy()
    order = np.argsort(labels.numpy()); sim = sim[order][:, order]
    n_pos = labels.sum().item()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(sim, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Cosine similarity")
    ax.axhline(len(order) - n_pos - 0.5, color="yellow", lw=1.5, ls="--")
    ax.axvline(len(order) - n_pos - 0.5, color="yellow", lw=1.5, ls="--")
    ax.set_title("Radiomics ↔ Genomics Similarity")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()
    print(f"  [✓] Embedding similarity → {save_path}")


def plot_pca_latents(model, dataset, device, save_path="crgp_pca_latents.png"):
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        rad, gen, clin, labels, images = batch
        rad_emb, gen_emb, clin_emb, _, _ = model(rad.to(device), gen.to(device), clin.to(device))
    all_embs = np.concatenate([rad_emb.cpu().numpy(),
                               gen_emb.cpu().numpy(),
                               clin_emb.cpu().numpy()])
    pca    = PCA(n_components=2)
    all_2d = pca.fit_transform(all_embs)
    N      = len(labels)
    labels_np = labels.numpy()
    wt, alt   = labels_np == 0, labels_np == 1

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    for ax, (name, emb, color) in zip(axes, [
        ("Radiomics", all_2d[:N],    "#4E79A7"),
        ("Genomics",  all_2d[N:2*N], "#F28E2B"),
        ("Clinical",  all_2d[2*N:],  "#59A14F"),
    ]):
        ax.scatter(emb[wt,  0], emb[wt,  1], c="#aab0bb", s=35, alpha=0.7,
                   edgecolors="white", lw=0.4, label="BAP1-wt")
        ax.scatter(emb[alt, 0], emb[alt, 1], c=color,     s=50, alpha=0.9,
                   edgecolors="white", lw=0.4, label="BAP1-alt")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.legend(); ax.grid(alpha=0.2)
    plt.suptitle("PCA of Latent Embeddings", y=1.01)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.show()
    print(f"  [✓] PCA plot → {save_path}")


def plot_pca_cross_modal_overlay(model, dataset, device, save_path="crgp_pca_overlay.png"):
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        rad, gen, clin, labels, images = batch
        rad_emb, gen_emb, clin_emb, _, _ = model(rad.to(device), gen.to(device), clin.to(device))
    all_embs  = np.concatenate([rad_emb.cpu().numpy(),
                                gen_emb.cpu().numpy(),
                                clin_emb.cpu().numpy()])
    pca       = PCA(n_components=2).fit(all_embs)
    all_2d    = pca.transform(all_embs)
    labels_np = labels.numpy(); N = len(labels_np)
    rad_2d, gen_2d, clin_2d = all_2d[:N], all_2d[N:2*N], all_2d[2*N:]
    wt_idx, alt_idx = np.where(labels_np == 0)[0], np.where(labels_np == 1)[0]

    fig, ax = plt.subplots(figsize=(9, 7))
    for i in wt_idx:
        ax.plot(*np.stack([rad_2d[i], gen_2d[i], clin_2d[i]]).T,
                c="#cccccc", lw=0.6, alpha=0.5, zorder=1)
    for i in alt_idx:
        ax.plot(*np.stack([rad_2d[i], gen_2d[i], clin_2d[i]]).T,
                c="#e08060", lw=1.0, alpha=0.6, zorder=2)
    for emb, marker, color, lbl in [
        (rad_2d, "o", "#4E79A7", "Radiomics"),
        (gen_2d, "s", "#F28E2B", "Genomics"),
        (clin_2d,"^", "#59A14F", "Clinical"),
    ]:
        ax.scatter(emb[wt_idx,  0], emb[wt_idx,  1], marker=marker, c=color,
                   s=30, alpha=0.6, edgecolors="white", lw=0.3, zorder=3)
        ax.scatter(emb[alt_idx, 0], emb[alt_idx, 1], marker=marker, c=color,
                   s=55, alpha=0.95, edgecolors="black", lw=0.5, label=lbl, zorder=4)
    legend_elements = (
        [mpatches.Patch(color=c, label=l)
         for c, l in zip(["#4E79A7","#F28E2B","#59A14F"],
                         ["Radiomics","Genomics","Clinical"])] +
        [Line2D([0],[0], marker="o", color="w", markerfacecolor=c,
                markersize=7, label=l)
         for c, l in zip(["#555","#e08060"],
                         ["BAP1-wt (gray)","BAP1-alt (orange)"])]
    )
    ax.legend(handles=legend_elements, loc="upper right", framealpha=0.8)
    ax.set(xlabel="PC1", ylabel="PC2", title="Cross-modal alignment in PCA space")
    ax.grid(alpha=0.2)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.show()
    print(f"  [✓] Cross-modal overlay → {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main(args):
    DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EMBED_DIM  = 128
    LAMBDA_C   = 0.4
    K_FOLDS    = 5

    print(f"\n{'='*60}\n  CRGP — TCGA-KIRC  |  device: {DEVICE}  |  mode: {args.mode.upper()}\n{'='*60}")
    df = load_and_merge(mode=args.mode)

    n_nifti = df["Image"].notna().sum() if "Image" in df.columns else 0
    print(f"  NIfTI volumes available: {n_nifti}/{len(df)}")

    radiomic_cols = [c for c in df.columns if c.startswith(RADIOMIC_PREFIX)]
    labels_np     = df[LABEL_COL].values
    pos_weight    = (labels_np == 0).sum() / max((labels_np == 1).sum(), 1)
    class_weights = torch.tensor([1.0, float(pos_weight)], device=DEVICE)

    skf          = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, labels_np), 1):
        print(f"\n{'─'*60}\n  FOLD {fold}/{K_FOLDS}  |  train={len(train_idx)}  val={len(val_idx)}\n{'─'*60}")

        train_ds = RadiogenomicsDataset(
            df.iloc[train_idx].reset_index(drop=True), radiomic_cols, fit_scalers=True)
        val_ds   = RadiogenomicsDataset(
            df.iloc[val_idx].reset_index(drop=True),   radiomic_cols,
            rad_scaler=train_ds.rad_scaler, clin_scaler=train_ds.clin_scaler)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                                  sampler=make_weighted_sampler(train_ds.labels),
                                  num_workers=2, pin_memory=True)
        val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                                  shuffle=False, num_workers=2, pin_memory=True)

        model = CRGPModel(
            radiomic_dim=len(radiomic_cols),
            genomic_dim=len(GENOMIC_COLS),
            clinical_dim=len(CLINICAL_COLS),
            embed_dim=EMBED_DIM,
            clip_model_name=args.clip_model,
            freeze_clip=args.freeze_clip,
        ).to(DEVICE)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

        if args.ckpt and fold == 1 and os.path.exists(args.ckpt):
            load_checkpoint(model, args.ckpt, optimizer, DEVICE)

        history = {k: [] for k in [
            "train_total","train_contrastive","train_cls","train_acc",
            "val_total","val_cls","val_acc","val_auc",
        ]}
        best_auc, best_state = 0.0, None
        ckpt_path = os.path.join(CKPT_DIR, f"crgp_fold{fold}_{args.mode}.pt")

        for epoch in range(1, args.epochs + 1):
            t = train_epoch(model, train_loader, optimizer, DEVICE, class_weights, LAMBDA_C)
            v = evaluate(model, val_loader, DEVICE, class_weights)

            # val loss (for logging only)
            model.eval(); v_loss = {"total": 0.0, "cls": 0.0}
            with torch.no_grad():
                for batch in val_loader:
                    rad, gen, clin, lbl, imgs = batch
                    rad, gen, clin, lbl = rad.to(DEVICE), gen.to(DEVICE), clin.to(DEVICE), lbl.to(DEVICE)
                    has_img = imgs.abs().sum(dim=[1,2,3]) > 0
                    img_in  = imgs.to(DEVICE) if has_img.any() else None
                    r_e, g_e, c_e, lgts, img_e = model(rad, gen, clin, img_in)
                    _, bd = crgp_loss(r_e, g_e, c_e, lgts, lbl,
                                      model.temperature, class_weights, LAMBDA_C, img_e)
                    for k in v_loss: v_loss[k] += bd[k]
            v_loss = {k: val / len(val_loader) for k, val in v_loss.items()}
            scheduler.step()

            for k, val in zip(history, [
                t["total"], t["contrastive"], t["cls"], t["acc"],
                v_loss["total"], v_loss["cls"], v["acc"], v["auc"],
            ]):
                history[k].append(val)

            print(f"  Ep {epoch:02d}/{args.epochs} | "
                  f"L {t['total']:.4f} (NCE {t['contrastive']:.4f} CE {t['cls']:.4f}) | "
                  f"Acc {t['acc']:.1f}% | AUC_val {v['auc']:.3f} | τ {model.temperature.item():.3f}")

            if v["auc"] > best_auc:
                best_auc  = v["auc"]
                best_state = {k: val.clone() for k, val in model.state_dict().items()}
                save_checkpoint(model, optimizer, epoch, history, ckpt_path)

        if best_state:
            model.load_state_dict(best_state)
        final = evaluate(model, val_loader, DEVICE, class_weights)
        fold_results.append(final)
        print(f"\n  Fold {fold}: AUC={final['auc']:.3f}  Acc={final['acc']:.1f}%")
        print(classification_report(final["labels"], final["preds"],
                                    target_names=["BAP1-wt","BAP1-alt"], zero_division=0))

        if fold == 1:
            plot_training_curves(history,  f"crgp_training_fold1_{args.mode}.png")
            plot_confusion_and_roc(final,  f"crgp_eval_fold1_{args.mode}.png")
            plot_embedding_similarity(model, val_ds, DEVICE, f"crgp_emb_fold1_{args.mode}.png")
            plot_pca_latents(model,        val_ds, DEVICE, f"crgp_pca_fold1_{args.mode}.png")
            plot_pca_cross_modal_overlay(model, val_ds, DEVICE, f"crgp_overlay_fold1_{args.mode}.png")

    aucs = [r["auc"] for r in fold_results]
    accs = [r["acc"] for r in fold_results]
    print(f"\n{'='*60}\n  5-FOLD SUMMARY ({args.mode.upper()})")
    print(f"  AUC : {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    print(f"  Acc : {np.mean(accs):.1f}% ± {np.std(accs):.1f}%\n{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CRGP — TCGA-KIRC")
    parser.add_argument("--mode",        default="2d",        choices=["2d","3d"])
    parser.add_argument("--epochs",      default=30,          type=int)
    parser.add_argument("--batch_size",  default=16,          type=int)
    parser.add_argument("--lr",          default=1e-3,        type=float)
    parser.add_argument("--ckpt",        default=None,        type=str)
    parser.add_argument("--clip_model",  default="ViT-B/32",  type=str)
    parser.add_argument("--freeze_clip", action="store_true", default=True)
    main(parser.parse_args())
    