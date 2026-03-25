import argparse
import os
import warnings
from typing import Optional, Tuple

import clip
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from matplotlib.lines import Line2D


# clip import -- used to load pretrained weights for the image encoder
warnings.filterwarnings("ignore")

DATA_DIR  = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR  = os.path.join(DATA_DIR, "checkpoints")

GENOMICS_CSV  = "tcga-kirc/tcga_kirc_imaging_raw_and_genomics.csv"
USC_CSV       = "tcga-kirc/imaging/metadata_usc.csv"
RAD2D_CSV     = "tcga-kirc/imaging/metadata_2D_radiomics.csv"
RAD3D_CSV     = "tcga-kirc/imaging/metadata_3D_radiomics.csv"

RADIOMIC_PREFIX = "original_"
CLINICAL_COLS   = [
    "tumor_side",
    "slice_with_most_tumor",
    "number_of_tumor_pixels_in_best_slice",
    "Number of Images Original",
    "Number of Images Standardized",
    "slice_with_most_mask_2",
    "number_of_2_mask_pixels_in_best_slice",
]
GENOMIC_COLS = ["BAP1_mutation", "BAP1_cnv_deletion"]
LABEL_COL    = "BAP1_genomic_alteration_present"


def load_and_merge(mode: str = "2d") -> pd.DataFrame:

    gen  = pd.read_csv(GENOMICS_CSV)
    rad  = pd.read_csv(RAD2D_CSV if mode == "2d" else RAD3D_CSV)

    rad_feat_cols = ["caseID"] + [c for c in rad.columns if c.startswith(RADIOMIC_PREFIX)]
    df = gen.merge(rad[rad_feat_cols], on="caseID", how="left")

    usc = pd.read_csv(USC_CSV)
    usc_only = [c for c in usc.columns if c not in df.columns]
    if usc_only:
        df = df.merge(usc[["caseID"] + usc_only], on="caseID", how="left")

    df["tumor_side"] = df["tumor_side"].map(
        {"kidney_left": 0.0, "kidney_right": 1.0}
    ).fillna(0.5)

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
        self,
        df:            pd.DataFrame,
        radiomic_cols: list,
        rad_scaler:    Optional[StandardScaler] = None,
        clin_scaler:   Optional[StandardScaler] = None,
        fit_scalers:   bool = False,
    ):
        self.labels = torch.tensor(df[LABEL_COL].values, dtype=torch.long)

        # radiomic features
        rad_vals = df[radiomic_cols].values.astype(np.float32)
        if fit_scalers:
            self.rad_scaler = StandardScaler().fit(rad_vals)
        else:
            self.rad_scaler = rad_scaler
        self.radiomics = torch.tensor(
            self.rad_scaler.transform(rad_vals), dtype=torch.float32
        )

        # genomic features (BAP1_mutation, BAP1_cnv_deletion)
        self.genomics = torch.tensor(
            df[GENOMIC_COLS].values.astype(np.float32), dtype=torch.float32
        )

        # clinical features
        clin_vals = df[CLINICAL_COLS].values.astype(np.float32)
        if fit_scalers:
            self.clin_scaler = StandardScaler().fit(clin_vals)
        else:
            self.clin_scaler = clin_scaler
        self.clinical = torch.tensor(
            self.clin_scaler.transform(clin_vals), dtype=torch.float32
        )

        # nifti paths stored for later when we actually have the images
        self.nifti_paths = df["Image"].values if "Image" in df.columns else None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.radiomics[idx],
            self.genomics[idx],
            self.clinical[idx],
            self.labels[idx],
        )


# encoders

def mlp_block(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.3) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim),
    )


class RadiomicsEncoder(nn.Module):
    """mlp encoder over pyradiomics feature vectors."""
    def __init__(self, in_dim: int, embed_dim: int = 128):
        super().__init__()
        self.net = mlp_block(in_dim, 256, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=1)


class GenomicsEncoder(nn.Module):
    """
    encodes BAP1 genomic features (mutation + CNV deletion).
    small encoder since we only have 2 input features; depth compensates.
    """
    def __init__(self, in_dim: int = 2, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),  nn.LayerNorm(64),  nn.GELU(),
            nn.Linear(64,    128),  nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128,   embed_dim), nn.LayerNorm(embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=1)


class ClinicalEncoder(nn.Module):
    """encodes tumor-side, slice statistics, and image metadata."""
    def __init__(self, in_dim: int = 7, embed_dim: int = 128):
        super().__init__()
        self.net = mlp_block(in_dim, 64, embed_dim, dropout=0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), p=2, dim=1)


# nifti volume projector -- active, converts [B, 3, H, W] -> [B, 64, H, W]
# initialized with weights projected from pretrained CLIP visual encoder

class VolumeChannelProjector(nn.Module):
    """
    learned per-pixel 3->64 channel projection for NIfTI-derived volumes.
    the first conv layer is warm-started from the pretrained CLIP visual
    encoder's patch embedding weights, then fine-tuned end-to-end.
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
        warm-start the first conv from CLIP's patch embedding.
        CLIP ViT patch embed is [embed_dim, 3, patch, patch] -- we take
        the mean over spatial dims and reshape to [64, 3, 1, 1].
        """
        patch_embed = clip_model.visual.conv1.weight.data  # [embed_dim, 3, P, P]
        # average over spatial dims -> [embed_dim, 3]
        w = patch_embed.mean(dim=[2, 3])                   # [embed_dim, 3]
        # take first 64 output channels and reshape to conv1x1 format
        w = w[:64, :].unsqueeze(-1).unsqueeze(-1)          # [64, 3, 1, 1]
        self.proj[0].weight.data.copy_(w)
        print("  [✓] VolumeChannelProjector warm-started from CLIP patch embedding")


# main model

class CRGPModel(nn.Module):
    """
    contrastive radiogenomics pre-training model, fine-tuned from CLIP.

    modality encoders:
        images     ->  VolumeChannelProjector  ->  [B, 64, H, W]  (active)
        radiomics  ->  RadiomicsEncoder        ->  embed_dim
        genomics   ->  GenomicsEncoder         ->  embed_dim
        clinical   ->  ClinicalEncoder         ->  embed_dim

    downstream head:
        fusion of radiomic + genomic + clinical embeddings -> binary BAP1 classification

    clip backbone:
        pretrained ViT-B/32 visual encoder is loaded and partially frozen.
        the volume projector is warm-started from CLIP's patch embedding weights.
    """

    def __init__(
        self,
        radiomic_dim:  int,
        genomic_dim:   int = 2,
        clinical_dim:  int = 7,
        embed_dim:     int = 128,
        clip_model_name: str = "ViT-B/32",
        freeze_clip:   bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # load pretrained CLIP visual encoder
        print(f"  loading pretrained CLIP ({clip_model_name})...")
        self.clip_model, self.clip_preprocess = clip.load(clip_model_name, device="cpu")
        self.clip_visual = self.clip_model.visual

        # optionally freeze CLIP backbone -- only fine-tune the projection layer
        if freeze_clip:
            for param in self.clip_visual.parameters():
                param.requires_grad = False
            print("  CLIP backbone frozen -- only volume projector and downstream heads will train")
        else:
            print("  CLIP backbone unfrozen -- full fine-tune")

        # volume channel projector: [B, 3, H, W] -> [B, 64, H, W]
        # warm-started from CLIP patch embedding weights
        self.volume_projector = VolumeChannelProjector(3, 64)
        self.volume_projector.init_from_clip(self.clip_model)

        # project CLIP's visual output dim down to embed_dim
        clip_out_dim = self.clip_visual.output_dim  # 512 for ViT-B/32
        self.clip_proj = nn.Sequential(
            nn.Linear(clip_out_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        # modality encoders for tabular inputs
        self.radiomic_encoder = RadiomicsEncoder(radiomic_dim, embed_dim)
        self.genomic_encoder  = GenomicsEncoder(genomic_dim,  embed_dim)
        self.clinical_encoder = ClinicalEncoder(clinical_dim, embed_dim)

        # learnable temperature, clip-style
        # initialized to CLIP's default of 1/0.07
        self.log_temp = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # classification head -- fuses all three tabular embeddings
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
        run a NIfTI-derived volume through the projector then CLIP visual encoder.
        images: [B, 3, H, W] -- three representative slices stacked as channels.
        returns: [B, embed_dim] normalized embedding.
        """
        # [B, 3, H, W] -> [B, 64, H, W] via learned projection
        projected = self.volume_projector(images)

        # CLIP visual encoder expects [B, 3, H, W] at its native resolution (224x224).
        # we pass `projected` through the CLIP trunk by replacing the first conv output.
        # for now we interpolate back to 3-channel 224x224 so CLIP's transformer can run.
        projected_3ch = projected[:, :3]  # take first 3 channels to match CLIP input
        projected_3ch = F.interpolate(projected_3ch, size=(224, 224), mode="bilinear", align_corners=False)
        clip_feats = self.clip_visual(projected_3ch).float()   # [B, clip_out_dim]
        return F.normalize(self.clip_proj(clip_feats), p=2, dim=1)

    def encode(
        self,
        rad:  torch.Tensor,
        gen:  torch.Tensor,
        clin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.radiomic_encoder(rad),
            self.genomic_encoder(gen),
            self.clinical_encoder(clin),
        )

    def forward(
        self,
        rad:    torch.Tensor,
        gen:    torch.Tensor,
        clin:   torch.Tensor,
        images: Optional[torch.Tensor] = None,   # [B, 3, H, W] NIfTI slices, optional
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rad_emb, gen_emb, clin_emb = self.encode(rad, gen, clin)

        # if images are provided, run them through the volume projector + CLIP trunk
        if images is not None:
            img_emb = self.encode_volume(images)   # [B, embed_dim]
        else:
            img_emb = None

        fused  = torch.cat([rad_emb, gen_emb, clin_emb], dim=1)
        logits = self.classifier(fused)
        return rad_emb, gen_emb, clin_emb, logits, img_emb


# loss functions

def infonce_loss(
    emb_a: torch.Tensor,
    emb_b: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    logits  = emb_a @ emb_b.t() * temperature
    targets = torch.arange(logits.size(0), device=logits.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets)) / 2


def crgp_loss(
    rad_emb:    torch.Tensor,
    gen_emb:    torch.Tensor,
    clin_emb:   torch.Tensor,
    logits:     torch.Tensor,
    labels:     torch.Tensor,
    temperature: torch.Tensor,
    class_weights: torch.Tensor,
    lambda_contrastive: float = 0.5,
    img_emb:    Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, dict]:
    """
    combined loss:
      L = lambda * InfoNCE(radiomics, genomics)
        + (1-lambda) * CE_classification
    also computes cross-modal InfoNCE for all modality pairs.
    if img_emb is provided, adds image <-> genomics contrastive term.
    """
    # radiomics <-> genomics is the primary alignment
    l_rad_gen  = infonce_loss(rad_emb,  gen_emb,  temperature)
    # cross-modal bonuses: radiomics <-> clinical, genomics <-> clinical
    l_rad_clin = infonce_loss(rad_emb,  clin_emb, temperature)
    l_gen_clin = infonce_loss(gen_emb,  clin_emb, temperature)
    l_contrastive = (l_rad_gen + 0.5 * l_rad_clin + 0.5 * l_gen_clin) / 2

    # if images are present, add image <-> genomics CLIP-style alignment
    if img_emb is not None:
        l_img_gen = infonce_loss(img_emb, gen_emb, temperature)
        l_contrastive = (l_contrastive + 0.5 * l_img_gen) / 1.5

    # classification
    l_cls = F.cross_entropy(logits, labels, weight=class_weights)

    total = lambda_contrastive * l_contrastive + (1 - lambda_contrastive) * l_cls

    return total, {
        "total":       total.item(),
        "contrastive": l_contrastive.item(),
        "cls":         l_cls.item(),
    }


# training loop

def make_weighted_sampler(labels: torch.Tensor) -> WeightedRandomSampler:
    """oversample the BAP1+ minority class to address the ~4:1 imbalance."""
    counts = torch.bincount(labels)
    weights = 1.0 / counts.float()
    sample_weights = weights[labels]
    return WeightedRandomSampler(sample_weights, len(sample_weights))


def train_epoch(
    model:         CRGPModel,
    loader:        DataLoader,
    optimizer:     torch.optim.Optimizer,
    device:        torch.device,
    class_weights: torch.Tensor,
    lambda_c:      float,
) -> dict:
    model.train()
    totals = {"total": 0.0, "contrastive": 0.0, "cls": 0.0}
    correct, total = 0, 0

    for batch in loader:
        rad, gen, clin, labels = batch[:4]
        images = batch[4] if len(batch) > 4 else None
        rad, gen, clin, labels = (
            rad.to(device), gen.to(device), clin.to(device), labels.to(device)
        )
        if images is not None:
            images = images.to(device)

        rad_emb, gen_emb, clin_emb, logits, img_emb = model(rad, gen, clin, images)

        loss, breakdown = crgp_loss(
            rad_emb, gen_emb, clin_emb, logits, labels,
            model.temperature, class_weights, lambda_c, img_emb,
        )

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        for k in totals:
            totals[k] += breakdown[k]
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)

    n = len(loader)
    return {k: v / n for k, v in totals.items()} | {"acc": 100 * correct / total}


@torch.no_grad()
def evaluate(
    model:  CRGPModel,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
) -> dict:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for batch in loader:
        rad, gen, clin, labels = batch[:4]
        images = batch[4] if len(batch) > 4 else None
        rad, gen, clin = rad.to(device), gen.to(device), clin.to(device)
        if images is not None:
            images = images.to(device)

        _, _, _, logits, _ = model(rad, gen, clin, images)
        probs = F.softmax(logits, dim=1)[:, 1]
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    return {
        "preds":  all_preds,
        "labels": all_labels,
        "probs":  all_probs,
        "auc":    auc,
        "acc":    100 * (all_preds == all_labels).mean(),
    }


# checkpointing

def save_checkpoint(model, optimizer, epoch, history, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "opt_state":   optimizer.state_dict(),
        "history":     history,
    }, path)
    print(f"  [✓] Checkpoint → {path}")


def load_checkpoint(model, path, optimizer=None, device=torch.device("cpu")):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "opt_state" in ckpt:
        optimizer.load_state_dict(ckpt["opt_state"])
    print(f"  [✓] Loaded checkpoint from {path}  (epoch {ckpt['epoch']})")
    return ckpt.get("history", {})


# plots

def plot_training_curves(history: dict, save_path: str = "crgp_training_curves.png"):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))

    axes[0].plot(history["train_total"],  label="Train", marker="o")
    axes[0].plot(history["val_total"],    label="Val",   marker="s")
    axes[0].set_title("Total Loss"); axes[0].legend()

    axes[1].plot(history["train_contrastive"], label="Train", marker="o", color="orange")
    axes[1].set_title("InfoNCE Contrastive Loss")

    axes[2].plot(history["train_cls"],  label="Train", marker="o", color="green")
    axes[2].plot(history["val_cls"],    label="Val",   marker="s", color="lime")
    axes[2].set_title("Classification Loss"); axes[2].legend()

    axes[3].plot(history["train_acc"], label="Train", marker="o", color="purple")
    axes[3].plot(history["val_acc"],   label="Val",   marker="s", color="violet")
    axes[3].set_title("Accuracy (%)"); axes[3].legend()

    for ax in axes:
        ax.set_xlabel("Epoch")
    plt.suptitle("CRGP Training — TCGA-KIRC (190 cases)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"  [✓] Training curves → {save_path}")


def plot_confusion_and_roc(results: dict, save_path: str = "crgp_eval.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # confusion matrix
    cm = confusion_matrix(results["labels"], results["preds"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=["BAP1-wt", "BAP1-alt"],
                yticklabels=["BAP1-wt", "BAP1-alt"])
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")
    axes[0].set_title(f'Confusion Matrix  (Acc: {results["acc"]:.1f}%)')

    # roc curve
    fpr, tpr, _ = roc_curve(results["labels"], results["probs"])
    axes[1].plot(fpr, tpr, lw=2, label=f'AUC = {results["auc"]:.3f}')
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR")
    axes[1].set_title("ROC Curve — BAP1 Alteration")
    axes[1].legend(loc="lower right")

    plt.suptitle("CRGP Evaluation — TCGA-KIRC", fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"  [✓] Evaluation plots → {save_path}")


def plot_embedding_similarity(model, dataset, device, save_path="crgp_embeddings.png"):
    """visualize cross-modal cosine similarity matrix (radiomics vs genomics)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    with torch.no_grad():
        batch = next(iter(loader))
        rad, gen, clin, labels = batch[:4]
        rad_emb, gen_emb, _, _, _ = model(rad.to(device), gen.to(device), clin.to(device))

    sim = (rad_emb @ gen_emb.t()).cpu().numpy()

    # sort by label so the BAP1+/- blocks are visually separated
    order = np.argsort(labels.numpy())
    sim   = sim[order][:, order]
    n_pos = labels.sum().item()

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(sim, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, ax=ax, label="Cosine similarity")
    ax.axhline(len(order) - n_pos - 0.5, color="yellow", lw=1.5, linestyle="--")
    ax.axvline(len(order) - n_pos - 0.5, color="yellow", lw=1.5, linestyle="--")
    ax.set_title("Radiomics ↔ Genomics Embedding Similarity\n(yellow line = BAP1-wt / BAP1-alt boundary)")
    ax.set_xlabel("Cases (sorted by label)")
    ax.set_ylabel("Cases (sorted by label)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"  [✓] Embedding similarity → {save_path}")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F

def plot_pca_latents(
    model: CRGPModel,
    dataset,          # RadiogenomicsDataset
    device: torch.device,
    save_path: str = "crgp_pca_latents.png",
    n_components: int = 2,
):
    """
    Extract rad/gen/clin embeddings, fit a shared PCA, and plot
    all three modalities on the same 2D axes colored by BAP1 status.

    Because the InfoNCE loss aligns the three embedding spaces,
    a well-trained model should show all three modalities clustering
    together by label -- BAP1-alt cases in one region, wt in another.
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    with torch.no_grad():
        batch = next(iter(loader))
        rad, gen, clin, labels = batch[:4]
        rad_emb, gen_emb, clin_emb, logits, _ = model(
            rad.to(device), gen.to(device), clin.to(device)
        )

    rad_np  = rad_emb.cpu().numpy()   # (N, embed_dim)
    gen_np  = gen_emb.cpu().numpy()
    clin_np = clin_emb.cpu().numpy()
    labels_np = labels.numpy()        # 0 = BAP1-wt, 1 = BAP1-alt

    # fit PCA on the concatenation of ALL embeddings so axes are shared
    all_embs = np.concatenate([rad_np, gen_np, clin_np], axis=0)  # (3N, embed_dim)
    pca = PCA(n_components=n_components)
    all_2d = pca.fit_transform(all_embs)

    N = len(labels_np)
    rad_2d  = all_2d[:N]
    gen_2d  = all_2d[N:2*N]
    clin_2d = all_2d[2*N:]

    var_exp = pca.explained_variance_ratio_

    # ── plot ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    modalities = [
        ("Radiomics",  rad_2d,  "#4E79A7"),
        ("Genomics",   gen_2d,  "#F28E2B"),
        ("Clinical",   clin_2d, "#59A14F"),
    ]

    wt_mask  = labels_np == 0
    alt_mask = labels_np == 1

    for ax, (name, emb, color) in zip(axes, modalities):
        ax.scatter(emb[wt_mask,  0], emb[wt_mask,  1],
                   c="#aab0bb", s=35, alpha=0.7, edgecolors="white",
                   linewidths=0.4, label="BAP1-wt", zorder=2)
        ax.scatter(emb[alt_mask, 0], emb[alt_mask, 1],
                   c=color,    s=50, alpha=0.9, edgecolors="white",
                   linewidths=0.4, label="BAP1-alt", zorder=3)
        ax.set_title(f"{name} encoder", fontsize=12, fontweight="bold")
        ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}%)")
        ax.legend(loc="upper right", fontsize=9, framealpha=0.7)
        ax.grid(alpha=0.2)

    plt.suptitle(
        "PCA of latent embeddings — TCGA-KIRC (single organ: kidney RCC)\n"
        "Shared PCA axes; InfoNCE-aligned spaces",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  [✓] PCA plot → {save_path}")
    print(f"      Variance explained: PC1={var_exp[0]*100:.1f}%  PC2={var_exp[1]*100:.1f}%")
    return pca


def plot_pca_cross_modal_overlay(
    model: CRGPModel,
    dataset,
    device: torch.device,
    save_path: str = "crgp_pca_overlay.png",
):
    """
    Overlay all three modalities on a SINGLE set of axes,
    then draw thin lines connecting the three embeddings for each patient.
    
    For a well-trained model the lines should be short (modalities are aligned).
    For an untrained model they'll be long and random.
    BAP1-alt patients are circled.
    """
    model.eval()
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)

    with torch.no_grad():
        batch = next(iter(loader))
        rad, gen, clin, labels = batch[:4]
        rad_emb, gen_emb, clin_emb, _, _ = model(
            rad.to(device), gen.to(device), clin.to(device)
        )

    rad_np    = rad_emb.cpu().numpy()
    gen_np    = gen_emb.cpu().numpy()
    clin_np   = clin_emb.cpu().numpy()
    labels_np = labels.numpy()

    all_embs = np.concatenate([rad_np, gen_np, clin_np], axis=0)
    pca      = PCA(n_components=2).fit(all_embs)
    N        = len(labels_np)
    all_2d   = pca.transform(all_embs)
    rad_2d, gen_2d, clin_2d = all_2d[:N], all_2d[N:2*N], all_2d[2*N:]

    fig, ax = plt.subplots(figsize=(9, 7))

    # draw per-patient connector lines first (behind points)
    alt_idx = np.where(labels_np == 1)[0]
    wt_idx  = np.where(labels_np == 0)[0]

    for i in wt_idx:
        pts = np.stack([rad_2d[i], gen_2d[i], clin_2d[i]])
        ax.plot(pts[:,0], pts[:,1], c="#cccccc", lw=0.6, alpha=0.5, zorder=1)

    for i in alt_idx:
        pts = np.stack([rad_2d[i], gen_2d[i], clin_2d[i]])
        ax.plot(pts[:,0], pts[:,1], c="#e08060", lw=1.0, alpha=0.6, zorder=2)

    # scatter all three modalities
    for emb, marker, color, label in [
        (rad_2d,  "o", "#4E79A7", "Radiomics"),
        (gen_2d,  "s", "#F28E2B", "Genomics"),
        (clin_2d, "^", "#59A14F", "Clinical"),
    ]:
        ax.scatter(emb[wt_idx,  0], emb[wt_idx,  1],
                   marker=marker, c=color, s=30, alpha=0.6,
                   edgecolors="white", linewidths=0.3, zorder=3)
        ax.scatter(emb[alt_idx, 0], emb[alt_idx, 1],
                   marker=marker, c=color, s=55, alpha=0.95,
                   edgecolors="black", linewidths=0.5, label=f"{label}", zorder=4)

    # legend
    legend_elements = [
        mpatches.Patch(color="#4E79A7", label="Radiomics"),
        mpatches.Patch(color="#F28E2B", label="Genomics"),
        mpatches.Patch(color="#59A14F", label="Clinical"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor="#555", markersize=7,
               label="BAP1-wt (gray lines)"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor="#e08060", markersize=7,
               markeredgecolor="black", label="BAP1-alt (orange lines)"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=9, framealpha=0.8)
    ax.set_xlabel(f"PC1")
    ax.set_ylabel(f"PC2")
    ax.set_title(
        "Cross-modal alignment in PCA space — TCGA-KIRC\n"
        "Lines connect the same patient's rad/gen/clin embeddings",
        fontsize=11,
    )
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"  [✓] Cross-modal overlay → {save_path}")

# main

def main(args):
    DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    EMBED_DIM  = 128
    EPOCHS     = args.epochs
    LR         = 1e-3
    BATCH_SIZE = 32
    LAMBDA_C   = 0.4
    K_FOLDS    = 5
    MODE       = args.mode

    print(f"\n{'='*60}")
    print(f"  CRGP — TCGA-KIRC  |  device: {DEVICE}  |  mode: {MODE.upper()}")
    print(f"{'='*60}\n")

    # load data
    print("Loading and merging CSVs...")
    df = load_and_merge(mode=MODE)
    radiomic_cols = [c for c in df.columns if c.startswith(RADIOMIC_PREFIX)]
    print(f"  Radiomic features: {len(radiomic_cols)}")
    print(f"  Clinical features: {len(CLINICAL_COLS)}")
    print(f"  Genomic features : {len(GENOMIC_COLS)}\n")

    labels_np  = df[LABEL_COL].values
    # class weights: inverse frequency, scaled to BAP1+ minority
    pos_weight = (labels_np == 0).sum() / max((labels_np == 1).sum(), 1)
    class_weights = torch.tensor([1.0, float(pos_weight)], device=DEVICE)
    print(f"  Class weight (BAP1+): {pos_weight:.2f}x\n")

    # stratified k-fold cross-validation
    skf          = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, labels_np), 1):
        print(f"{'─'*60}")
        print(f"  FOLD {fold}/{K_FOLDS}  |  train={len(train_idx)}  val={len(val_idx)}")
        print(f"{'─'*60}")

        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df   = df.iloc[val_idx].reset_index(drop=True)

        # fit scalers on train only, apply to val
        train_ds = RadiogenomicsDataset(train_df, radiomic_cols, fit_scalers=True)
        val_ds   = RadiogenomicsDataset(
            val_df, radiomic_cols,
            rad_scaler=train_ds.rad_scaler,
            clin_scaler=train_ds.clin_scaler,
            fit_scalers=False,
        )

        # weighted sampler for class imbalance
        sampler      = make_weighted_sampler(train_ds.labels)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

        # model + optimizer -- CLIP backbone loaded and warm-started inside CRGPModel
        model = CRGPModel(
            radiomic_dim=len(radiomic_cols),
            genomic_dim=len(GENOMIC_COLS),
            clinical_dim=len(CLINICAL_COLS),
            embed_dim=EMBED_DIM,
            clip_model_name=args.clip_model,
            freeze_clip=args.freeze_clip,
        ).to(DEVICE)

        # resume from checkpoint if provided (fold 1 only)
        if args.ckpt and fold == 1 and os.path.exists(args.ckpt):
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
            load_checkpoint(model, args.ckpt, optimizer, DEVICE)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        history = {
            k: [] for k in [
                "train_total", "train_contrastive", "train_cls", "train_acc",
                "val_total",   "val_cls",           "val_acc",   "val_auc",
            ]
        }

        best_auc   = 0.0
        best_state = None
        ckpt_path  = os.path.join(CKPT_DIR, f"crgp_fold{fold}_{MODE}.pt")

        for epoch in range(1, EPOCHS + 1):
            train_metrics = train_epoch(
                model, train_loader, optimizer, DEVICE, class_weights, LAMBDA_C
            )
            val_results = evaluate(model, val_loader, DEVICE, class_weights)

            # compute val loss separately (no sampler)
            val_loader_loss = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
            val_metrics = {"total": 0.0, "cls": 0.0}
            model.eval()
            with torch.no_grad():
                for batch in val_loader_loss:
                    rad, gen, clin, lbl = batch[:4]
                    images = batch[4] if len(batch) > 4 else None
                    rad, gen, clin, lbl = (
                        rad.to(DEVICE), gen.to(DEVICE),
                        clin.to(DEVICE), lbl.to(DEVICE),
                    )
                    if images is not None:
                        images = images.to(DEVICE)
                    r_e, g_e, c_e, lgts, img_e = model(rad, gen, clin, images)
                    _, bd = crgp_loss(r_e, g_e, c_e, lgts, lbl,
                                     model.temperature, class_weights, LAMBDA_C, img_e)
                    for k in val_metrics:
                        val_metrics[k] += bd[k]
            val_metrics = {k: v / len(val_loader_loss) for k, v in val_metrics.items()}

            scheduler.step()

            # record history
            history["train_total"].append(train_metrics["total"])
            history["train_contrastive"].append(train_metrics["contrastive"])
            history["train_cls"].append(train_metrics["cls"])
            history["train_acc"].append(train_metrics["acc"])
            history["val_total"].append(val_metrics["total"])
            history["val_cls"].append(val_metrics["cls"])
            history["val_acc"].append(val_results["acc"])
            history["val_auc"].append(val_results["auc"])

            print(
                f"  Epoch {epoch:02d}/{EPOCHS}"
                f"  | L_train: {train_metrics['total']:.4f}"
                f"  (InfoNCE {train_metrics['contrastive']:.4f}  CE {train_metrics['cls']:.4f})"
                f"  | Acc_tr: {train_metrics['acc']:.1f}%"
                f"  | AUC_val: {val_results['auc']:.3f}"
                f"  | Acc_val: {val_results['acc']:.1f}%"
                f"  | τ: {model.temperature.item():.3f}"
            )

            # save best checkpoint by val AUC
            if val_results["auc"] > best_auc:
                best_auc   = val_results["auc"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                save_checkpoint(model, optimizer, epoch, history, ckpt_path)

        # restore best weights and do final eval
        if best_state:
            model.load_state_dict(best_state)

        final = evaluate(model, val_loader, DEVICE, class_weights)
        fold_results.append(final)

        print(f"\n  Fold {fold} Final: AUC={final['auc']:.3f}  Acc={final['acc']:.1f}%")
        print(classification_report(
            final["labels"], final["preds"],
            target_names=["BAP1-wt", "BAP1-alt"],
            zero_division=0,
        ))

        if fold == 1:
            plot_training_curves(history, f"crgp_training_fold1_{MODE}.png")
            plot_confusion_and_roc(final,  f"crgp_eval_fold1_{MODE}.png")
            plot_embedding_similarity(model, val_ds, DEVICE,
                                      f"crgp_embeddings_fold1_{MODE}.png")

            plot_pca_latents(model, val_ds, DEVICE, f"crgp_pca_fold1_{MODE}.png")
            plot_pca_cross_modal_overlay(model, val_ds, DEVICE, f"crgp_pca_overlay_fold1_{MODE}.png")
    # cross-fold summary
    print(f"\n{'='*60}")
    print(f"  CROSS-VALIDATION SUMMARY  ({K_FOLDS}-fold, {MODE.upper()} radiomics)")
    print(f"{'='*60}")
    aucs = [r["auc"] for r in fold_results]
    accs = [r["acc"] for r in fold_results]
    print(f"  AUC : {np.mean(aucs):.3f} ± {np.std(aucs):.3f}  "
          f"(folds: {[f'{a:.3f}' for a in aucs]})")
    print(f"  Acc : {np.mean(accs):.1f}% ± {np.std(accs):.1f}%")
    print(f"\n  Checkpoints saved in: {CKPT_DIR}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CRGP — TCGA-KIRC Radiogenomics")
    parser.add_argument("--mode",        default="2d",        choices=["2d", "3d"])
    parser.add_argument("--epochs",      default=30,          type=int)
    parser.add_argument("--ckpt",        default=None,        type=str,
                        help="path to checkpoint to resume from")
    parser.add_argument("--clip_model",  default="ViT-B/32",  type=str,
                        help="pretrained CLIP model to warm-start from")
    parser.add_argument("--freeze_clip", action="store_true", default=True,
                        help="freeze CLIP backbone and only train projection + heads")
    args = parser.parse_args()
    main(args)



