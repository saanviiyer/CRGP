import argparse
import os
import warnings
from typing import Optional, Tuple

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

# ── Paths & constants ──────────────────────────────────────────────────────────

DATA_DIR  = os.path.dirname(os.path.abspath(__file__))
CKPT_DIR  = os.path.join(DATA_DIR, "checkpoints")
META_PATH = os.path.join(DATA_DIR, "metadata.parquet")

GENOMICS_CSV = "tcga-kirc/tcga_kirc_imaging_raw_and_genomics.csv"
USC_CSV      = "tcga-kirc/imaging/metadata_usc.csv"
RAD2D_CSV    = "tcga-kirc/imaging/metadata_2D_radiomics.csv"
RAD3D_CSV    = "tcga-kirc/imaging/metadata_3D_radiomics.csv"

RADIOMIC_PREFIX = "original_"
CLINICAL_COLS   = [
    "tumor_side", "slice_with_most_tumor", "number_of_tumor_pixels_in_best_slice",
    "Number of Images Original", "Number of Images Standardized",
    "slice_with_most_mask_2", "number_of_2_mask_pixels_in_best_slice",
]
GENOMIC_COLS = ["BAP1_mutation", "BAP1_cnv_deletion"]
LABEL_COL    = "BAP1_genomic_alteration_present"
SEQ_LENGTH   = 512


# ── Metadata inspection ────────────────────────────────────────────────────────

def load_metadata(path: str = META_PATH) -> pd.DataFrame:
    """Load and print a summary of metadata.parquet, focusing on variant_sequence."""
    df = pd.read_parquet(path)
    print(f"\n{'='*60}")
    print(f"  metadata.parquet  —  {len(df)} rows x {len(df.columns)} cols")
    print(f"{'='*60}")
    print(df.dtypes.to_string())
    print(f"\nNull counts:\n{df.isnull().sum().to_string()}")

    if "variant_sequence" in df.columns:
        populated = df["variant_sequence"].notna().sum()
        missing   = df["variant_sequence"].isna().sum()
        sample    = df["variant_sequence"].dropna().iloc[0] if populated else ""
        lengths   = df["variant_sequence"].dropna().str.len()
        print(f"\nvariant_sequence")
        print(f"  populated : {populated}  |  missing : {missing}  ({100*missing/len(df):.1f}%)")
        print(f"  sample    : {str(sample)[:80]}{'...' if len(str(sample)) > 80 else ''}")
        print(f"  length    : min={lengths.min()}  median={lengths.median():.0f}  max={lengths.max()}")

    print(f"\nFirst 5 rows:")
    print(df.head().to_string())
    print(f"{'='*60}\n")
    return df


# ── Data loading & merging ─────────────────────────────────────────────────────

def load_and_merge(mode: str = "2d") -> pd.DataFrame:
    gen = pd.read_csv(GENOMICS_CSV)
    rad = pd.read_csv(RAD2D_CSV if mode == "2d" else RAD3D_CSV)

    rad_cols = ["caseID"] + [c for c in rad.columns if c.startswith(RADIOMIC_PREFIX)]
    df = gen.merge(rad[rad_cols], on="caseID", how="left")

    usc      = pd.read_csv(USC_CSV)
    usc_only = [c for c in usc.columns if c not in df.columns]
    if usc_only:
        df = df.merge(usc[["caseID"] + usc_only], on="caseID", how="left")

    # merge variant_sequence from metadata.parquet if available
    if os.path.exists(META_PATH):
        meta   = pd.read_parquet(META_PATH)
        id_col = next((c for c in ["caseID", "case_id", "patient_id", "submitter_id"]
                       if c in meta.columns), None)
        if id_col and "variant_sequence" in meta.columns:
            df = df.merge(
                meta[[id_col, "variant_sequence"]].rename(columns={id_col: "caseID"}),
                on="caseID", how="left",
            )
            n_seq = df["variant_sequence"].notna().sum()
            print(f"  [INFO] Merged variant_sequence: {n_seq}/{len(df)} cases populated")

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


# ── Dataset ────────────────────────────────────────────────────────────────────

class RadiogenomicsDataset(Dataset):
    def __init__(self, df: pd.DataFrame, radiomic_cols: list,
                 rad_scaler: Optional[StandardScaler] = None,
                 clin_scaler: Optional[StandardScaler] = None,
                 fit_scalers: bool = False):
        self.labels = torch.tensor(df[LABEL_COL].values, dtype=torch.long)

        rad_vals  = df[radiomic_cols].values.astype(np.float32)
        clin_vals = df[CLINICAL_COLS].values.astype(np.float32)

        self.rad_scaler  = StandardScaler().fit(rad_vals)  if fit_scalers else rad_scaler
        self.clin_scaler = StandardScaler().fit(clin_vals) if fit_scalers else clin_scaler

        self.radiomics = torch.tensor(self.rad_scaler.transform(rad_vals),   dtype=torch.float32)
        self.clinical  = torch.tensor(self.clin_scaler.transform(clin_vals), dtype=torch.float32)
        self.genomics  = torch.tensor(df[GENOMIC_COLS].values.astype(np.float32), dtype=torch.float32)

        # raw sequences for DNASequenceEncoder; empty string signals missing
        self.sequences = df["variant_sequence"].tolist() \
                         if "variant_sequence" in df.columns else [""] * len(df)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return (self.radiomics[idx], self.genomics[idx],
                self.clinical[idx], self.labels[idx],
                self.sequences[idx] if pd.notna(self.sequences[idx]) else "")


# ── Encoders ───────────────────────────────────────────────────────────────────

def mlp_block(in_dim: int, hidden: int, out_dim: int, dropout: float = 0.3) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim),
    )


class RadiomicsEncoder(nn.Module):
    """Tabular radiomic features -> L2-normalised embedding."""
    def __init__(self, in_dim: int, embed_dim: int = 128):
        super().__init__()
        self.net = mlp_block(in_dim, 256, embed_dim)

    def forward(self, x): return F.normalize(self.net(x), p=2, dim=1)


class ClinicalEncoder(nn.Module):
    """Clinical/imaging metadata -> L2-normalised embedding."""
    def __init__(self, in_dim: int = 7, embed_dim: int = 128):
        super().__init__()
        self.net = mlp_block(in_dim, 64, embed_dim, dropout=0.2)

    def forward(self, x): return F.normalize(self.net(x), p=2, dim=1)


class CT3DEncoder(nn.Module):
    """
    Lightweight 3D CNN for volumetric kidney CT scans.
    Input:  (B, 1, D, H, W) single-channel greyscale volume.
    Output: (B, embed_dim)  L2-normalised embedding.
    BatchNorm3d after each conv stabilises training on small medical cohorts.
    """
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1,  16,  3, padding=1), nn.BatchNorm3d(16),  nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(16, 32,  3, padding=1), nn.BatchNorm3d(32),  nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(32, 64,  3, padding=1), nn.BatchNorm3d(64),  nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(64, 128, 3, padding=1), nn.BatchNorm3d(128), nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)), nn.Flatten(),
            nn.Linear(128, embed_dim),
        )

    def forward(self, x): return F.normalize(self.net(x), p=2, dim=1)


class DNASequenceEncoder(nn.Module):
    """
    Conv1D encoder for raw nucleotide sequences from variant_sequence column.
    Input:  list[str] of ATCG strings, or (B, 4, seq_length) one-hot tensor.
    Output: (B, embed_dim) embedding; rows with empty/missing sequences are zeroed.
    """
    def __init__(self, embed_dim: int = 128, seq_length: int = SEQ_LENGTH):
        super().__init__()
        self.seq_length = seq_length
        self.net = nn.Sequential(
            nn.Conv1d(4,   64,  kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64,  128, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.proj = nn.Linear(256, embed_dim)

    def one_hot_encode(self, sequences: list) -> Tuple[torch.Tensor, torch.Tensor]:
        mapping    = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        enc        = torch.zeros(len(sequences), 4, self.seq_length)
        valid_mask = torch.ones(len(sequences), dtype=torch.bool)
        for i, seq in enumerate(sequences):
            if not seq:
                valid_mask[i] = False
                continue
            for j, nt in enumerate(seq[:self.seq_length].upper()):
                if nt in mapping:
                    enc[i, mapping[nt], j] = 1.0
        return enc, valid_mask

    def forward(self, x) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        valid_mask = None
        if isinstance(x, list):
            x, valid_mask = self.one_hot_encode(x)
        x   = x.to(next(self.parameters()).device)
        emb = F.normalize(self.proj(self.net(x)), p=2, dim=1)
        if valid_mask is not None:
            emb = emb.clone()
            emb[~valid_mask.to(emb.device)] = 0.0   # zero-out missing sequences
        return emb, valid_mask


class MutationEncoder(nn.Module):
    """
    Transformer encoder for somatic mutation profiles (gene x patient matrix).

    Input:  (B, G) float tensor.
            Rows = patients, columns = genes/tumour features.
            Values in [0, 1]: binary presence/absence, VAF, copy-number ratio, etc.
    Output: (B, embed_dim) L2-normalised embedding.

    Each gene is a token: learned identity embedding + linear projection of its
    scalar value. A small transformer captures gene co-occurrence; genes with
    value 0 are masked from attention to avoid noise domination.
    """
    def __init__(self, num_genes: int, embed_dim: int = 128,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gene_embed  = nn.Embedding(num_genes, embed_dim)
        self.value_proj  = nn.Linear(1, embed_dim)
        self.layer_norm  = nn.LayerNorm(embed_dim)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embed_dim, nhead=nhead, dim_feedforward=embed_dim * 4,
                dropout=dropout, batch_first=True,
            ),
            num_layers=num_layers,
        )
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.register_buffer("gene_ids", torch.arange(num_genes))

    def forward(self, mutation_matrix: torch.Tensor) -> torch.Tensor:
        B, G     = mutation_matrix.shape
        gene_ids = self.gene_ids.unsqueeze(0).expand(B, -1)
        tokens   = self.layer_norm(
            self.gene_embed(gene_ids) +
            self.value_proj(mutation_matrix.unsqueeze(-1))
        )
        pad_mask = (mutation_matrix == 0)
        out      = self.transformer(tokens, src_key_padding_mask=pad_mask)
        return F.normalize(self.proj(out.mean(dim=1)), p=2, dim=1)


class GenomicFusion(nn.Module):
    """
    Fuses DNASequenceEncoder and MutationEncoder embeddings.
    Cross-attention: sequence queries mutation context, then concat + MLP.
    Falls back gracefully to whichever single modality is available.
    """
    def __init__(self, embed_dim: int = 128, nhead: int = 4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, nhead, batch_first=True)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim), nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, seq_emb=None, mut_emb=None):
        if seq_emb is None and mut_emb is None:
            raise ValueError("At least one genomic modality required.")
        if seq_emb is None: return F.normalize(mut_emb, p=2, dim=1)
        if mut_emb is None: return F.normalize(seq_emb, p=2, dim=1)
        attn_out, _ = self.cross_attn(
            seq_emb.unsqueeze(1), mut_emb.unsqueeze(1), mut_emb.unsqueeze(1)
        )
        return F.normalize(self.proj(torch.cat([seq_emb, attn_out.squeeze(1)], dim=1)), p=2, dim=1)


# ── Full model ─────────────────────────────────────────────────────────────────

class RadiogenomicCLIP(nn.Module):
    """
    Contrastive radiogenomics model for TCGA-KIRC (BAP1 alteration).

    Modalities
    ----------
    ct_volume       (B,1,D,H,W)  -> CT3DEncoder
    radiomics       (B, R)        -> RadiomicsEncoder
    variant_sequence list[str]    -> DNASequenceEncoder
    mutation_matrix (B, G)        -> MutationEncoder  (vals in [0,1])
    clinical        (B, C)        -> ClinicalEncoder

    All encoders project to the same embed_dim space.
    Training: symmetric InfoNCE across modality pairs + cross-entropy on BAP1 label.
    """
    def __init__(self, radiomic_dim: int, num_genes: int,
                 clinical_dim: int = 7, embed_dim: int = 128,
                 seq_length: int = SEQ_LENGTH):
        super().__init__()
        self.ct_encoder     = CT3DEncoder(embed_dim)
        self.radiomic_enc   = RadiomicsEncoder(radiomic_dim, embed_dim)
        self.clinical_enc   = ClinicalEncoder(clinical_dim, embed_dim)
        self.dna_encoder    = DNASequenceEncoder(embed_dim, seq_length)
        self.mut_encoder    = MutationEncoder(num_genes, embed_dim)
        self.genomic_fusion = GenomicFusion(embed_dim)
        self.logit_scale    = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.classifier     = nn.Sequential(
            nn.Linear(embed_dim * 3, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(128, 64),            nn.LayerNorm(64),  nn.GELU(), nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    @property
    def temperature(self): return self.logit_scale.exp().clamp(max=100)

    def encode_genomic(self, sequences=None, mutation_matrix=None):
        seq_emb = self.dna_encoder(sequences)[0] if sequences is not None else None
        mut_emb = self.mut_encoder(mutation_matrix) if mutation_matrix is not None else None
        # if all sequences in batch are empty, treat as missing
        if seq_emb is not None and isinstance(sequences, list) and all(s == "" for s in sequences):
            seq_emb = None
        return self.genomic_fusion(seq_emb, mut_emb)

    def forward(self, radiomics, clinical,
                sequences=None, mutation_matrix=None, ct_volume=None):
        rad_emb  = self.radiomic_enc(radiomics)
        clin_emb = self.clinical_enc(clinical)
        gen_emb  = self.encode_genomic(sequences, mutation_matrix)
        ct_emb   = self.ct_encoder(ct_volume) if ct_volume is not None else None
        fused    = torch.cat([rad_emb, clin_emb, gen_emb], dim=1)
        return rad_emb, clin_emb, gen_emb, ct_emb, self.classifier(fused)

    def info_nce_loss(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        logits  = self.temperature * a @ b.t()
        targets = torch.arange(logits.size(0), device=logits.device)
        return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets)) / 2


# ── Loss ───────────────────────────────────────────────────────────────────────

def crgp_loss(model, rad_emb, clin_emb, gen_emb, ct_emb,
              logits, labels, class_weights, lambda_c: float = 0.4):
    l_c = (model.info_nce_loss(rad_emb, clin_emb) * 1.0 +
           model.info_nce_loss(rad_emb, gen_emb)  * 0.5 +
           model.info_nce_loss(clin_emb, gen_emb) * 0.5) / 2.0
    if ct_emb is not None:
        l_c = (l_c + 0.5 * model.info_nce_loss(ct_emb, gen_emb)) / 1.5
    l_cls = F.cross_entropy(logits, labels, weight=class_weights)
    total = lambda_c * l_c + (1 - lambda_c) * l_cls
    return total, {"total": total.item(), "contrastive": l_c.item(), "cls": l_cls.item()}


# ── Training helpers ───────────────────────────────────────────────────────────

def make_weighted_sampler(labels: torch.Tensor) -> WeightedRandomSampler:
    weights = 1.0 / torch.bincount(labels).float()
    return WeightedRandomSampler(weights[labels], len(labels))


def train_epoch(model, loader, optimizer, device, class_weights, lambda_c=0.4) -> dict:
    model.train()
    totals = {"total": 0.0, "contrastive": 0.0, "cls": 0.0}
    correct, total = 0, 0

    for rad, gen_bin, clin, labels, seqs in loader:
        rad, clin, labels = rad.to(device), clin.to(device), labels.to(device)
        rad_e, clin_e, gen_e, ct_e, logits = model(
            rad, clin, sequences=list(seqs), mutation_matrix=gen_bin.to(device)
        )
        loss, bd = crgp_loss(model, rad_e, clin_e, gen_e, ct_e,
                             logits, labels, class_weights, lambda_c)
        optimizer.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        for k in totals: totals[k] += bd[k]
        correct += (logits.argmax(1) == labels).sum().item()
        total   += labels.size(0)

    return {k: v / len(loader) for k, v in totals.items()} | {"acc": 100 * correct / total}


@torch.no_grad()
def evaluate(model, loader, device, class_weights) -> dict:
    model.eval()
    preds_all, labels_all, probs_all = [], [], []

    for rad, gen_bin, clin, labels, seqs in loader:
        rad, clin = rad.to(device), clin.to(device)
        _, _, _, _, logits = model(rad, clin, sequences=list(seqs),
                                   mutation_matrix=gen_bin.to(device))
        preds_all.extend(logits.argmax(1).cpu().numpy())
        labels_all.extend(labels.numpy())
        probs_all.extend(F.softmax(logits, dim=1)[:, 1].cpu().numpy())

    preds, labels, probs = map(np.array, (preds_all, labels_all, probs_all))
    auc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else 0.0
    return {"preds": preds, "labels": labels, "probs": probs,
            "auc": auc, "acc": 100 * (preds == labels).mean()}


# ── Checkpointing ──────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch, history, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"epoch": epoch, "model_state": model.state_dict(),
                "opt_state": optimizer.state_dict(), "history": history}, path)
    print(f"  [checkpointed] epoch {epoch} -> {path}")


def load_checkpoint(model, path, optimizer=None, device=torch.device("cpu")):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    if optimizer and "opt_state" in ckpt:
        optimizer.load_state_dict(ckpt["opt_state"])
    print(f"  [loaded] checkpoint epoch {ckpt['epoch']} from {path}")
    return ckpt.get("history", {})


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot_training_curves(history: dict, save_path: str = "crgp_training_curves.png"):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    specs = [
        ("Total Loss",          "train_total",       "val_total",  None),
        ("InfoNCE Loss",        "train_contrastive",  None,        "orange"),
        ("Classification Loss", "train_cls",          "val_cls",   "green"),
        ("Accuracy (%)",        "train_acc",          "val_acc",   "purple"),
    ]
    val_colors = {None: None, "orange": "goldenrod", "green": "lime", "purple": "violet"}
    for ax, (title, tr_key, val_key, color) in zip(axes, specs):
        ax.plot(history[tr_key], label="Train", marker="o", **({} if not color else {"color": color}))
        if val_key:
            ax.plot(history[val_key], label="Val", marker="s",
                    **({} if not color else {"color": val_colors[color]}))
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend()
    plt.suptitle("CRGP Training — TCGA-KIRC", fontweight="bold")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()
    print(f"  [saved] {save_path}")


def plot_confusion_and_roc(results: dict, save_path: str = "crgp_eval.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(confusion_matrix(results["labels"], results["preds"]),
                annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=["BAP1-wt", "BAP1-alt"], yticklabels=["BAP1-wt", "BAP1-alt"])
    axes[0].set(xlabel="Predicted", ylabel="Actual",
                title=f'Confusion Matrix (Acc: {results["acc"]:.1f}%)')
    fpr, tpr, _ = roc_curve(results["labels"], results["probs"])
    axes[1].plot(fpr, tpr, lw=2, label=f'AUC = {results["auc"]:.3f}')
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set(xlabel="FPR", ylabel="TPR", title="ROC — BAP1 Alteration")
    axes[1].legend(loc="lower right")
    plt.suptitle("CRGP Evaluation — TCGA-KIRC", fontweight="bold")
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.show()
    print(f"  [saved] {save_path}")


def plot_pca_latents(model, dataset, device, save_path="crgp_pca.png"):
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(dataset, batch_size=len(dataset))))
        rad, gen_bin, clin, labels, seqs = batch
        rad_e, clin_e, gen_e, _, _ = model(
            rad.to(device), clin.to(device),
            sequences=list(seqs), mutation_matrix=gen_bin.to(device)
        )
    labels_np = labels.numpy()
    all_embs  = np.concatenate([rad_e.cpu().numpy(), gen_e.cpu().numpy(), clin_e.cpu().numpy()])
    pca       = PCA(n_components=2)
    all_2d    = pca.fit_transform(all_embs)
    N         = len(labels_np)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    for ax, (name, emb, color) in zip(axes, [
        ("Radiomics", all_2d[:N],    "#4E79A7"),
        ("Genomics",  all_2d[N:2*N], "#F28E2B"),
        ("Clinical",  all_2d[2*N:],  "#59A14F"),
    ]):
        wt, alt = labels_np == 0, labels_np == 1
        ax.scatter(emb[wt,  0], emb[wt,  1], c="#aab0bb", s=35, alpha=0.7, edgecolors="white", lw=0.4, label="BAP1-wt")
        ax.scatter(emb[alt, 0], emb[alt, 1], c=color,     s=50, alpha=0.9, edgecolors="white", lw=0.4, label="BAP1-alt")
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.legend(); ax.grid(alpha=0.2)
    plt.suptitle("PCA of Latent Embeddings — TCGA-KIRC")
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.show()
    print(f"  [saved] {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main(args):
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}\n  CRGP — TCGA-KIRC  |  device: {DEVICE}  |  mode: {args.mode.upper()}\n{'='*60}")

    meta = load_metadata(META_PATH)

    print("Loading and merging CSVs...")
    df            = load_and_merge(mode=args.mode)
    radiomic_cols = [c for c in df.columns if c.startswith(RADIOMIC_PREFIX)]
    labels_np     = df[LABEL_COL].values
    pos_weight    = (labels_np == 0).sum() / max((labels_np == 1).sum(), 1)
    class_weights = torch.tensor([1.0, float(pos_weight)], device=DEVICE)

    # num_genes = BAP1 binary features for now; expand when full mutation matrix is ready
    NUM_GENES = len(GENOMIC_COLS)

    skf, fold_results = StratifiedKFold(n_splits=5, shuffle=True, random_state=42), []

    for fold, (train_idx, val_idx) in enumerate(skf.split(df, labels_np), 1):
        print(f"\n{'─'*60}\n  FOLD {fold}/5  |  train={len(train_idx)}  val={len(val_idx)}\n{'─'*60}")

        train_ds = RadiogenomicsDataset(df.iloc[train_idx].reset_index(drop=True),
                                        radiomic_cols, fit_scalers=True)
        val_ds   = RadiogenomicsDataset(df.iloc[val_idx].reset_index(drop=True),
                                        radiomic_cols,
                                        rad_scaler=train_ds.rad_scaler,
                                        clin_scaler=train_ds.clin_scaler)
        train_loader = DataLoader(train_ds, batch_size=32,
                                  sampler=make_weighted_sampler(train_ds.labels))
        val_loader   = DataLoader(val_ds, batch_size=32, shuffle=False)

        model = RadiogenomicCLIP(
            radiomic_dim=len(radiomic_cols), num_genes=NUM_GENES,
            clinical_dim=len(CLINICAL_COLS), embed_dim=128,
        ).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        if args.ckpt and fold == 1 and os.path.exists(args.ckpt):
            load_checkpoint(model, args.ckpt, optimizer, DEVICE)

        history   = {k: [] for k in ["train_total","train_contrastive","train_cls",
                                       "train_acc","val_total","val_cls","val_acc","val_auc"]}
        best_auc, best_state = 0.0, None
        ckpt_path = os.path.join(CKPT_DIR, f"crgp_fold{fold}_{args.mode}.pt")

        for epoch in range(1, args.epochs + 1):
            t = train_epoch(model, train_loader, optimizer, DEVICE, class_weights)
            v = evaluate(model, val_loader, DEVICE, class_weights)
            scheduler.step()

            for k, val in zip(history, [t["total"], t["contrastive"], t["cls"], t["acc"],
                                         t["total"], t["cls"], v["acc"], v["auc"]]):
                history[k].append(val)
            print(f"  Ep {epoch:02d}/{args.epochs} | "
                  f"L {t['total']:.4f} (NCE {t['contrastive']:.4f} CE {t['cls']:.4f}) | "
                  f"Acc {t['acc']:.1f}% | AUC_val {v['auc']:.3f} | tau {model.temperature.item():.3f}")

            if v["auc"] > best_auc:
                best_auc   = v["auc"]
                best_state = {k: v_.clone() for k, v_ in model.state_dict().items()}
                save_checkpoint(model, optimizer, epoch, history, ckpt_path)

        if best_state:
            model.load_state_dict(best_state)
        final = evaluate(model, val_loader, DEVICE, class_weights)
        fold_results.append(final)
        print(f"\n  Fold {fold}: AUC={final['auc']:.3f}  Acc={final['acc']:.1f}%")
        print(classification_report(final["labels"], final["preds"],
                                    target_names=["BAP1-wt", "BAP1-alt"], zero_division=0))

        if fold == 1:
            plot_training_curves(history, f"crgp_training_fold1_{args.mode}.png")
            plot_confusion_and_roc(final,  f"crgp_eval_fold1_{args.mode}.png")
            plot_pca_latents(model, val_ds, DEVICE, f"crgp_pca_fold1_{args.mode}.png")

    aucs = [r["auc"] for r in fold_results]
    accs = [r["acc"] for r in fold_results]
    print(f"\n{'='*60}\n  5-FOLD SUMMARY ({args.mode.upper()})")
    print(f"  AUC : {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")
    print(f"  Acc : {np.mean(accs):.1f}% +/- {np.std(accs):.1f}%\n{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Radiogenomic CLIP — TCGA-KIRC")
    parser.add_argument("--mode",   default="2d", choices=["2d", "3d"])
    parser.add_argument("--epochs", default=30,   type=int)
    parser.add_argument("--ckpt",   default=None, type=str)
    main(parser.parse_args())