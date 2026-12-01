"""Train a small causal Transformer on family-held-out Pfam sequences.

This is an initial, configurable run harness. It does not claim folding
capability. Run from the repository root with this file's Python interpreter.
"""

from dataclasses import asdict, dataclass
import csv
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Subset

import protein_sequence as data

@dataclass
class TrainConfig:
    seed: int = 0

    train_sequences: int = 50_000
    evaluation_sequences: int = 2_000

    batch_size: int = 16
    epochs: int = 10
    learning_rate: float = 3e-4
    weight_decay: float = 0.001

    d_model: int = 128
    n_heads: int = 8
    num_layers: int = 4
    feedforward_dim: int = 512
    dropout: float = 0.05
    max_length: int = 256

    log_every: int = 1
    plot_progress: bool = True
    plot_every: int = 10
    resume: bool = False

    checkpoint_every: int = 25
    pca_every: int = 25

    run_dir: Path = Path(__file__).parent / "protein_run_v3"
    checkpoint: Path = (
        Path(__file__).parent
        / "Checkpoints"
        / "protein_transformer_v3.pth"
    )


class ProteinTransformer(nn.Module):
    """Causal decoder-only Transformer with learned absolute positions."""

    def __init__(self, vocab_size, d_model, n_heads, num_layers,
                 feedforward_dim, max_length, dropout):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.max_length = max_length
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=data.PAD)
        self.position_embedding = nn.Embedding(max_length, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=feedforward_dim,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output = nn.Linear(d_model, vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight

    def forward(self, tokens, padding_mask):
        _, length = tokens.shape
        if length > self.max_length:
            raise ValueError(f"batch length {length} exceeds max_length={self.max_length}")
        positions = torch.arange(length, device=tokens.device)
        hidden = self.token_embedding(tokens) + self.position_embedding(positions)
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=tokens.device), diagonal=1
        )
        hidden = self.transformer(
            hidden, mask=causal_mask, src_key_padding_mask=~padding_mask
        )
        return self.output(hidden)


def make_collator(max_length):
    def collate(samples):
        clipped = []
        for x, y in samples:
            # Keep EOS when truncating, so each retained protein has a boundary.
            clipped.append((x[:max_length], y[:max_length]))
        xs, ys = zip(*clipped)
        x = pad_sequence(xs, batch_first=True, padding_value=data.PAD)
        y = pad_sequence(ys, batch_first=True, padding_value=data.PAD)
        return x, y, x.ne(data.PAD)
    return collate


def make_loaders(splits, cfg):
    rng = random.Random(cfg.seed)
    train = splits["train"]
    if cfg.train_sequences < 1:
        raise ValueError("train_sequences must be positive")
    chosen = list(range(len(train)))
    rng.shuffle(chosen)
    chosen = chosen[:min(cfg.train_sequences, len(chosen))]
    generator = torch.Generator().manual_seed(cfg.seed)
    collate = make_collator(cfg.max_length)
    train_loader = DataLoader(
        Subset(data.ProteinDataset(train), chosen), batch_size=cfg.batch_size,
        shuffle=True, generator=generator, collate_fn=collate,
        num_workers=0, pin_memory=torch.cuda.is_available(),
    )
    loaders = {"train": train_loader}
    evaluation_indices = {}
    for name in ("validation", "test"):
        indices = list(range(len(splits[name])))
        rng.shuffle(indices)
        # Bound first-run evaluation time while preserving deterministic sampling.
        evaluation_indices[name] = indices[:min(cfg.train_sequences, len(indices))]
        loaders[name] = DataLoader(
            Subset(data.ProteinDataset(splits[name]), evaluation_indices[name]), batch_size=cfg.batch_size,
            shuffle=False, collate_fn=collate, num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders, len(chosen), {name: len(ids) for name, ids in evaluation_indices.items()}, chosen


def evaluate(model, loader, device, amp_enabled=False):
    model.eval()
    total_loss = total_correct = total_tokens = 0
    with torch.no_grad():
        for x, y, mask in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=amp_enabled):
                logits = model(x, mask)
            valid = y.ne(data.PAD)
            total_loss += nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                ignore_index=data.PAD, reduction="sum",
            ).item()
            total_correct += ((logits.argmax(-1) == y) & valid).sum().item()
            total_tokens += valid.sum().item()
    if not total_tokens:
        raise ValueError("evaluation split contains no target tokens")
    mean_loss = total_loss / total_tokens
    return mean_loss, total_correct / total_tokens, math.exp(min(mean_loss, 80))


def plot_training_curves(history):
    epochs = np.arange(1, len(history["train"]) + 1)
    train_loss = [item[0] for item in history["train"]]
    val_loss = [item[0] for item in history["validation"]]
    train_acc = [item[1] for item in history["train"]]
    val_acc = [item[1] for item in history["validation"]]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
    ax_loss.plot(epochs, train_loss, label="train")
    ax_loss.plot(epochs, val_loss, label="validation")
    ax_loss.set(xlabel="epoch", ylabel="next-token cross entropy", title="Loss")
    ax_loss.legend()
    ax_acc.plot(epochs, train_acc, label="train")
    ax_acc.plot(epochs, val_acc, label="validation")
    ax_acc.set(xlabel="epoch", ylabel="next-token accuracy", title="Accuracy")
    ax_acc.legend()
    fig.tight_layout()
    return fig


def evaluate_baselines(train_proteins, evaluation_loader):
    """Unigram and previous-residue bigram baselines with Laplace smoothing."""
    vocab_size = len(data.VOCAB)
    unigram = np.ones(vocab_size, dtype=np.float64)
    bigram = np.ones((vocab_size, vocab_size), dtype=np.float64)
    for protein in train_proteins:
        tokens = data.encode(protein.sequence)
        for previous, target in zip(tokens[:-1], tokens[1:]):
            unigram[target] += 1
            bigram[previous, target] += 1
    unigram /= unigram.sum()
    bigram /= bigram.sum(axis=1, keepdims=True)
    totals = {name: [0.0, 0, 0] for name in ("unigram", "bigram")}
    for x, y, _ in evaluation_loader:
        for name, probabilities in (("unigram", unigram), ("bigram", bigram)):
            targets = y.numpy()
            valid = targets != data.PAD
            if name == "unigram":
                selected = probabilities[targets]
                predictions = np.full_like(targets, probabilities.argmax())
            else:
                selected = probabilities[x.numpy(), targets]
                predictions = probabilities[x.numpy()].argmax(axis=-1)
            loss = -np.log(selected[valid]).sum()
            totals[name][0] += loss
            totals[name][1] += valid.sum()
            totals[name][2] += int(((predictions == targets) & valid).sum())
    return {name: {"loss": values[0] / values[1], "accuracy": values[2] / values[1],
                   "perplexity": math.exp(values[0] / values[1])}
            for name, values in totals.items()}


def run_overfit_check(proteins, device, seed):
    """Check that a small fixed set can be memorized by the model and objective."""
    subset = proteins[:32]
    loader = DataLoader(data.ProteinDataset(subset), batch_size=8, shuffle=False,
                        collate_fn=make_collator(128))
    torch.manual_seed(seed)
    model = ProteinTransformer(len(data.VOCAB), 64, 4, 1, 128, 128, 0.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    for _ in range(50):
        model.train()
        for x, y, mask in loader:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, mask)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(),
                                               ignore_index=data.PAD)
            loss.backward()
            optimizer.step()
    loss, accuracy, _ = evaluate(model, loader, device)
    print(f"32-sequence overfit check after 50 epochs: loss={loss:.4f}, accuracy={accuracy:.4f}")
    if accuracy < 0.95:
        print("Memorization check did not reach 95%; inspect optimization and capacity.")


def append_metrics(path, rows):
    fields = ["epoch", "train_loss", "train_accuracy", "validation_loss",
              "validation_accuracy", "validation_perplexity"]
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def save_curves(history, path):
    epochs = np.arange(1, len(history["train"]) + 1)
    fig, (loss_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(12, 4))
    loss_ax.plot(epochs, [m[0] for m in history["train"]], label="train")
    loss_ax.plot(epochs, [m[0] for m in history["validation"]], label="validation")
    loss_ax.set(xlabel="epoch", ylabel="cross entropy", title="Next-token loss")
    loss_ax.legend()
    accuracy_ax.plot(epochs, [m[1] for m in history["train"]], label="train")
    accuracy_ax.plot(epochs, [m[1] for m in history["validation"]], label="validation")
    accuracy_ax.set(xlabel="epoch", ylabel="accuracy", title="Next-token accuracy")
    accuracy_ax.legend()
    fig.tight_layout()
    fig.savefig(path / "training_curves.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, [m[2] for m in history["validation"]])
    ax.set(xlabel="epoch", ylabel="perplexity", title="Validation perplexity")
    fig.tight_layout()
    fig.savefig(path / "validation_perplexity.png", dpi=140)
    plt.close(fig)


def save_embedding_pca(model, epoch, path):
    matrix = model.token_embedding.weight.detach()[3:].float().cpu().numpy()
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    coordinates = u[:, :2] * singular[:2]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(coordinates[:, 0], coordinates[:, 1])
    for index, aa in enumerate(data.AMINO_ACIDS):
        ax.annotate(aa, coordinates[index], xytext=(4, 4), textcoords="offset points")
    ax.set(title=f"Amino acid embedding PCA, epoch {epoch}", xlabel="PC1", ylabel="PC2")
    fig.tight_layout()
    fig.savefig(path / f"embedding_pca_epoch_{epoch:04d}.png", dpi=140)
    plt.close(fig)


def train(model, loaders, cfg, device, optimizer, scaler, start_epoch=0, history=None):
    history = history or {name: [] for name in ("train", "validation")}
    amp_enabled = device.type == "cuda"
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for epoch in range(start_epoch + 1, cfg.epochs + 1):
        model.train()
        total_loss = total_correct = total_tokens = 0
        for x, y, mask in loaders["train"]:
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=amp_enabled):
                logits = model(x, mask)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                    ignore_index=data.PAD,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            valid = y.ne(data.PAD)
            count = valid.sum().item()
            total_loss += loss.item() * count
            total_correct += ((logits.argmax(-1) == y) & valid).sum().item()
            total_tokens += count
        train_metrics = (total_loss / total_tokens, total_correct / total_tokens)
        val_metrics = evaluate(model, loaders["validation"], device, amp_enabled)
        history["train"].append(train_metrics)
        history["validation"].append(val_metrics)
        append_metrics(cfg.run_dir / "metrics.csv", [{
            "epoch": epoch, "train_loss": train_metrics[0],
            "train_accuracy": train_metrics[1], "validation_loss": val_metrics[0],
            "validation_accuracy": val_metrics[1], "validation_perplexity": val_metrics[2],
        }])
        if epoch % cfg.pca_every == 0:
            save_embedding_pca(model, epoch, cfg.run_dir)
        if epoch % cfg.plot_every == 0 or epoch == cfg.epochs:
            save_curves(history, cfg.run_dir)
        if epoch % cfg.checkpoint_every == 0:
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scaler_state_dict": scaler.state_dict(), "history": history},
                       cfg.checkpoint)
        if epoch % cfg.log_every == 0:
            print(
                f"Epoch {epoch:4d}/{cfg.epochs} | "
                f"train loss {train_metrics[0]:.4f}, acc {train_metrics[1]:.4f} | "
                f"val loss {val_metrics[0]:.4f}, acc {val_metrics[1]:.4f}, "
                f"ppl {val_metrics[2]:.2f}"
            )
    print(f"Training time: {time.time() - started:.1f}s")
    return history


def main():
    cfg = TrainConfig()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    splits, counts = data.load_or_prepare_splits(seed=cfg.seed)
    loaders, used, evaluation_used, train_indices = make_loaders(splits, cfg)
    print(f"Training on {used:,} of {len(splits['train']):,} available training sequences")
    print(f"Evaluating on {evaluation_used['validation']:,} validation and "
          f"{evaluation_used['test']:,} test sequences")
    print(f"Maximum modeled length: {cfg.max_length} tokens including BOS/EOS")
    print("Initial loss near 13 is compatible with tied embeddings: default embedding "
          "scales can produce very large initial logits, unlike the log(23) uniform baseline.")
    run_overfit_check(splits["train"], device, cfg.seed)

    model = ProteinTransformer(
        len(data.VOCAB), cfg.d_model, cfg.n_heads, cfg.num_layers,
        cfg.feedforward_dim, cfg.max_length, cfg.dropout,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    train_proteins = [splits["train"][i] for i in train_indices]
    baselines = evaluate_baselines(train_proteins, loaders["validation"])
    print("Validation baselines:", baselines)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                                  weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch, history = 0, None
    if cfg.resume and cfg.checkpoint.exists():
        checkpoint = torch.load(cfg.checkpoint, map_location=device, weights_only=False)
        if "optimizer_state_dict" in checkpoint and "epoch" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scaler.load_state_dict(checkpoint.get("scaler_state_dict", {}))
            start_epoch, history = checkpoint["epoch"], checkpoint["history"]
            print(f"Resuming from epoch {start_epoch}")
        else:
            print("Existing checkpoint has no optimizer state. Starting a fresh run.")
    history = train(model, loaders, cfg, device, optimizer, scaler, start_epoch, history)
    test = evaluate(model, loaders["test"], device, device.type == "cuda")
    print(f"Held-out-family test loss {test[0]:.4f}, accuracy {test[1]:.4f}, perplexity {test[2]:.2f}")

    cfg.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {**asdict(cfg), "checkpoint": str(cfg.checkpoint)},
        "history": history,
        "test_metrics": {"loss": test[0], "accuracy": test[1], "perplexity": test[2]},
        "vocabulary": data.VOCAB,
    }, cfg.checkpoint)
    print(f"Checkpoint saved to {cfg.checkpoint}")


if __name__ == "__main__":
    main()
