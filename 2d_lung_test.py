import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix


# ── Datasets ──────────────────────────────────────────────────────────────────

class CTDataset(Dataset):
    LABEL_MAP = {"NSCLC": 0, "SCLC": 1}

    def __init__(self, csv_file, img_dir, transform=None):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        img_name = self.annotations.iloc[index, 0]
        label    = torch.tensor(self.LABEL_MAP[self.annotations.iloc[index, 3]], dtype=torch.long)
        image    = Image.open(os.path.join(self.img_dir, img_name)).convert("L")
        return self.transform(image) if self.transform else image, label


# ── Encoders ──────────────────────────────────────────────────────────────────

class CTEncoder(nn.Module):
    """CNN encoder for greyscale CT images → L2-normalised embedding."""
    def __init__(self, embed_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
            nn.Linear(64, embed_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


class DNASequenceEncoder(nn.Module):
    """Conv1D encoder for raw nucleotide sequences (one-hot, 4 channels)."""
    def __init__(self, embed_dim=128, seq_length=512):
        super().__init__()
        self.seq_length = seq_length
        self.net = nn.Sequential(
            nn.Conv1d(4, 64,  kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.proj = nn.Linear(256, embed_dim)

    def one_hot_encode(self, sequences):
        mapping = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
        enc = torch.zeros(len(sequences), 4, self.seq_length)
        for i, seq in enumerate(sequences):
            for j, nt in enumerate(seq[:self.seq_length].upper()):
                if nt in mapping:
                    enc[i, mapping[nt], j] = 1.0
        return enc

    def forward(self, x):
        if isinstance(x, list):
            x = self.one_hot_encode(x)
        x = x.to(next(self.parameters()).device)
        return F.normalize(self.proj(self.net(x)), p=2, dim=1)


class MutationEncoder(nn.Module):
    """
    Transformer encoder for per-patient somatic mutation profiles.

    Input: float tensor of shape (B, G) where G = number of genes.
           Values in [0, 1] — binary (0/1) or continuous (e.g. VAF, copy number).
    Each gene is treated as a token: its identity is embedded via a learnable
    gene embedding, then summed with a projected scalar mutation value.
    A small transformer captures gene–gene co-occurrence patterns before
    mean-pooling to a fixed embedding.
    """
    def __init__(self, num_genes: int, embed_dim: int = 128,
                 nhead: int = 4, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.gene_embed   = nn.Embedding(num_genes, embed_dim)           # gene identity
        self.value_proj   = nn.Linear(1, embed_dim)                      # scalar mutation → embed_dim
        self.layer_norm   = nn.LayerNorm(embed_dim)
        encoder_layer     = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=nhead, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True,
        )
        self.transformer  = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.proj         = nn.Linear(embed_dim, embed_dim)

        # fixed gene index buffer: [0, 1, ..., G-1]
        self.register_buffer("gene_ids", torch.arange(num_genes))

    def forward(self, mutation_matrix: torch.Tensor) -> torch.Tensor:
        """
        Args:
            mutation_matrix: (B, G) float tensor, values in [0, 1]
        Returns:
            (B, embed_dim) L2-normalised embedding
        """
        B, G = mutation_matrix.shape
        gene_ids = self.gene_ids.unsqueeze(0).expand(B, -1)              # (B, G)

        gene_tok  = self.gene_embed(gene_ids)                            # (B, G, D)
        val_tok   = self.value_proj(mutation_matrix.unsqueeze(-1))       # (B, G, D)
        tokens    = self.layer_norm(gene_tok + val_tok)                  # (B, G, D)

        # mask out genes with no mutation signal to avoid noise dominating
        pad_mask  = (mutation_matrix == 0)                               # (B, G) bool

        out       = self.transformer(tokens, src_key_padding_mask=pad_mask)
        pooled    = out.mean(dim=1)                                      # (B, D)
        return F.normalize(self.proj(pooled), p=2, dim=1)


# ── Genomic fusion ─────────────────────────────────────────────────────────────

class GenomicFusion(nn.Module):
    """
    Fuses DNASequenceEncoder and MutationEncoder embeddings.

    Both branches are independently L2-normalised in their encoders.
    Here we learn a weighted combination via cross-attention then project
    to the shared CLIP embedding space.

    If only one modality is available at inference, pass the other as None
    and the module falls back to the single available embedding.
    """
    def __init__(self, embed_dim: int = 128, nhead: int = 4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim, nhead, batch_first=True)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, seq_emb=None, mut_emb=None):
        if seq_emb is None and mut_emb is None:
            raise ValueError("At least one genomic modality must be provided.")
        if seq_emb is None:
            return F.normalize(mut_emb, p=2, dim=1)
        if mut_emb is None:
            return F.normalize(seq_emb, p=2, dim=1)

        # cross-attend: seq queries mutation context, then concat
        q   = seq_emb.unsqueeze(1)                                       # (B, 1, D)
        kv  = mut_emb.unsqueeze(1)                                       # (B, 1, D)
        attn_out, _ = self.cross_attn(q, kv, kv)                        # (B, 1, D)
        fused = torch.cat([seq_emb, attn_out.squeeze(1)], dim=1)        # (B, 2D)
        return F.normalize(self.proj(fused), p=2, dim=1)


# ── Full multimodal model ──────────────────────────────────────────────────────

class RadiogenomicCLIP(nn.Module):
    """
    CLIP-style model aligning CT imaging with genomic data (sequence + mutations).
    All three encoders produce embeddings in the same L2-normalised space.
    Training uses InfoNCE loss between CT and genomic embeddings.
    """
    def __init__(self, num_genes: int, embed_dim: int = 128, seq_length: int = 512):
        super().__init__()
        self.ct_encoder      = CTEncoder(embed_dim)
        self.dna_encoder     = DNASequenceEncoder(embed_dim, seq_length)
        self.mut_encoder     = MutationEncoder(num_genes, embed_dim)
        self.genomic_fusion  = GenomicFusion(embed_dim)
        self.label_embedding = nn.Embedding(2, embed_dim)
        self.logit_scale     = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def encode_ct(self, images):
        return self.ct_encoder(images)

    def encode_genomic(self, dna_sequences=None, mutation_matrix=None):
        seq_emb = self.dna_encoder(dna_sequences)   if dna_sequences   is not None else None
        mut_emb = self.mut_encoder(mutation_matrix) if mutation_matrix is not None else None
        return self.genomic_fusion(seq_emb, mut_emb)

    def forward(self, images=None, dna_sequences=None, mutation_matrix=None):
        ct_emb  = self.encode_ct(images)                                 if images          is not None else None
        gen_emb = self.encode_genomic(dna_sequences, mutation_matrix)   if (dna_sequences is not None or mutation_matrix is not None) else None
        return ct_emb, gen_emb

    def info_nce_loss(self, ct_emb, gen_emb):
        """Symmetric InfoNCE (CLIP) loss over a paired batch."""
        scale  = self.logit_scale.exp().clamp(max=100)
        logits = scale * ct_emb @ gen_emb.t()                           # (B, B)
        labels = torch.arange(logits.size(0), device=logits.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2


# ── Training helpers ───────────────────────────────────────────────────────────

def _class_logits(encoder_out, label_emb, scale=10.0):
    cls = F.normalize(label_emb(torch.tensor([0, 1], device=encoder_out.device)), p=2, dim=1)
    return encoder_out @ cls.t() * scale


def train_ct_only(model, train_loader, device, epochs=10):
    optimizer    = torch.optim.Adam(model.parameters(), lr=1e-3)
    class_weights = torch.tensor([1.0, 3.7], device=device)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            logits = _class_logits(model.ct_encoder(imgs), model.label_embedding)
            loss   = F.cross_entropy(logits, lbls, weight=class_weights)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
            correct    += (logits.argmax(1) == lbls).sum().item()
            total      += lbls.size(0)
        print(f"Epoch {epoch} | Loss: {total_loss/len(train_loader):.4f} | "
              f"Acc: {100*correct/total:.2f}%")


def train_radiogenomic_clip(model, ct_loader, device, num_genes,
                             epochs=10, batch_size=32):
    """Train the full CLIP model with synthetic paired (CT, genomic) data."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for imgs, _ in ct_loader:
            imgs = imgs.to(device)
            B    = imgs.size(0)
            mut  = torch.rand(B, num_genes, device=device)              # synthetic mutations in [0,1]

            ct_emb, gen_emb = model(images=imgs, mutation_matrix=mut)
            loss = model.info_nce_loss(ct_emb, gen_emb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch} | CLIP Loss: {total_loss/len(ct_loader):.4f}")


def generate_synthetic_dna(batch_size, seq_length=512):
    return [''.join(np.random.choice(list('ACGT'), seq_length)) for _ in range(batch_size)]


def validate(loader, model, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = _class_logits(model.ct_encoder(images.to(device)), model.label_embedding)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_labels.extend(labels.numpy())

    print("\n" + "="*50)
    print("TEST PERFORMANCE (CT ENCODER)")
    print("="*50)
    print(classification_report(all_labels, all_preds, zero_division=0,
          target_names=["NSCLC", "SCLC"]))

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["NSCLC", "SCLC"], yticklabels=["NSCLC", "SCLC"])
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.title('Confusion Matrix — CT Encoder'); plt.tight_layout(); plt.show()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    NUM_GENES = 1000
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    train_loader = DataLoader(CTDataset('train/_annotations.csv', 'train/', transform),
                              batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(CTDataset('test/_annotations.csv',  'test/',  transform),
                              batch_size=64, num_workers=2, pin_memory=True)

    model = RadiogenomicCLIP(num_genes=NUM_GENES, embed_dim=128, seq_length=512).to(device)

    print("── CT encoder pre-training ──")
    train_ct_only(model, train_loader, device, epochs=5)
    validate(test_loader, model, device)

    print("\n── Radiogenomic CLIP training ──")
    train_radiogenomic_clip(model, train_loader, device, NUM_GENES, epochs=5)