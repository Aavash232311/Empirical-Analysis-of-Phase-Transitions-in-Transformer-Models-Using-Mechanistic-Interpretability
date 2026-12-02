"""Causal Transformer with nonlinear Q, K, and V projections.

Uses the modular Fibonacci task, training loop, and analysis plots from
neural_net.py. Each QKV projection is a separate token-wise MLP. Attention
mixes tokens, and a residual FFN processes the result at each position.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from neural_net import (
    FibonacciTrainDataset,
    FibonacciValDataset,
    MLP,
    device,
    evaluate,
    plot_spectral_history,
    plot_training_curves,
    plot_trig_overview,
    save_checkpoint,
    train_model,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    p: int = 149
    seq_len: int = 2
    train_frac: float = 0.3
    data_seed: int = 0
    torch_seed: int = 0

    d_model: int = 128
    n_heads: int = 4
    num_layers: int = 1
    hidden_mlp: int = 512
    qkv_hidden: int = 64

    batch_size: int = 1000  # main() sets this to the training set size for full-batch training.
    lr: float = 1e-3
    weight_decay: float = 1.0
    epochs: int = 13500
    monitor_every: int = 50
    checkpoint_path: str | None = str(
        Path(__file__).resolve().parent / "Checkpoints" / "nonlinear_attention.pth"
    )

    @property
    def vocab_size(self) -> int:
        return self.p


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class NonlinearAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, qkv_hidden: int) -> None:
        super().__init__()
        if n_heads < 1 or d_model % n_heads:
            raise ValueError("n_heads must be positive and divide d_model")

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = MLP(d_model, qkv_hidden, d_model)
        self.k_proj = MLP(d_model, qkv_hidden, d_model)
        self.v_proj = MLP(d_model, qkv_hidden, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, positions, _ = x.shape
        return x.reshape(batch, positions, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, positions, width = x.shape
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        future = torch.ones(positions, positions, device=x.device, dtype=torch.bool).triu(1)
        probs = scores.masked_fill(future, float("-inf")).softmax(dim=-1)

        heads = probs @ v
        merged = heads.transpose(1, 2).reshape(batch, positions, width)
        return self.out_proj(merged)


class MinimalTransformer(nn.Module):
    """Residual attention and FFN blocks with the baseline embedding interface."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 52,
        n_heads: int = 4,
        num_layers: int = 1,
        max_seq_len: int = 20,
        hidden_mlp: int = 64,
        qkv_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.attention_layers = nn.ModuleList(
            NonlinearAttention(d_model, n_heads, qkv_hidden) for _ in range(num_layers)
        )
        self.mlp_layers = nn.ModuleList(
            MLP(d_model, hidden_mlp, d_model) for _ in range(num_layers)
        )
        self.out_proj = nn.Linear(d_model, vocab_size)

        std = 1.0 / math.sqrt(d_model)
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, std=std)
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Map token IDs [B, T] to vocabulary logits [B, T, vocab_size]."""
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = self.token_embed(tokens) + self.pos_embed(positions)
        for attention, mlp in zip(self.attention_layers, self.mlp_layers):
            x = x + attention(x)
            x = x + mlp(x)
        return self.out_proj(x)

    def token_embeddings(self) -> torch.Tensor:
        return self.token_embed.weight.detach()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = TrainConfig()
    torch.manual_seed(cfg.torch_seed)

    train_ds = FibonacciTrainDataset(
        mod=cfg.p, seq_len=cfg.seq_len, train_frac=cfg.train_frac, seed=cfg.data_seed,
    )
    val_ds = FibonacciValDataset(train_ds, num_samples=500)
    cfg.batch_size = len(train_ds)

    print(
        f"p={cfg.p}  vocab_size={cfg.vocab_size}  seq_len={cfg.seq_len}\n"
        f"Train sequences : {len(train_ds)}\n"
        f"Val sequences   : {len(val_ds)}\n"
        f"Unseen pairs    : {cfg.p ** 2 - len(train_ds.seen_pairs)} / {cfg.p ** 2}"
    )

    loader_options = {
        "batch_size": cfg.batch_size,
        "num_workers": 4,
        "pin_memory": device.type == "cuda",
        "persistent_workers": True,
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_options)
    val_loader = DataLoader(val_ds, **loader_options)

    model = MinimalTransformer(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        num_layers=cfg.num_layers,
        max_seq_len=cfg.seq_len,
        hidden_mlp=cfg.hidden_mlp,
        qkv_hidden=cfg.qkv_hidden,
    ).to(device)
    print(f"total parameters: {sum(p.numel() for p in model.parameters()):,}")

    history = train_model(model, train_loader, val_loader, cfg)
    _, val_acc = evaluate(model, val_loader)
    _, train_acc = evaluate(model, train_loader)
    print(f"\nFinal — train acc: {train_acc:.3f}  val acc: {val_acc:.3f}")

    if cfg.checkpoint_path:
        Path(cfg.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(model, history, cfg.checkpoint_path)

    plot_training_curves(history, title=f"p={cfg.p}, d={cfg.d_model}, nonlinear QKV")
    plot_spectral_history(history)
    plot_trig_overview(model, cfg)


if __name__ == "__main__":
    main()
