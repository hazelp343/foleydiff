"""Text conditioning.

The default :class:`HashingTextEncoder` needs no tokenizer download and no
pretrained weights: it hashes whitespace tokens into a fixed vocabulary and
learns embeddings over them, then contextualises with a tiny transformer. It is
deliberately swappable -- anything returning ``(batch, length, context_dim)``
embeddings (e.g. a frozen T5) can stand in for it in the pipeline.
"""

from __future__ import annotations

import hashlib
import re
from typing import List, Sequence

import torch
from torch import Tensor, nn

from ..config import TextEncoderConfig

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def _stable_hash(token: str, modulo: int) -> int:
    """A process-independent hash so token ids are reproducible across runs."""
    digest = hashlib.md5(token.encode("utf-8")).hexdigest()
    return int(digest, 16) % modulo


class HashingTextEncoder(nn.Module):
    """Hash tokens into a learned embedding space + a small transformer."""

    def __init__(self, config: TextEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or TextEncoderConfig()
        cfg = self.config
        # Index 0 is reserved as a learned null/padding token.
        self.token_emb = nn.Embedding(cfg.vocab_size + 1, cfg.embed_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.max_tokens, cfg.embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.embed_dim * 4,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers)

    @property
    def device(self) -> torch.device:
        return self.token_emb.weight.device

    def tokenize(self, text: str) -> List[int]:
        """Lowercase, split on word characters, hash to ``[1, vocab]`` ids."""
        tokens = _TOKEN_RE.findall(text.lower())[: self.config.max_tokens]
        ids = [_stable_hash(tok, self.config.vocab_size) + 1 for tok in tokens]
        return ids or [0]  # empty prompt -> a single null token

    def _batch_ids(self, prompts: Sequence[str]) -> Tensor:
        encoded = [self.tokenize(p) for p in prompts]
        length = max(len(ids) for ids in encoded)
        padded = [ids + [0] * (length - len(ids)) for ids in encoded]
        return torch.tensor(padded, dtype=torch.long, device=self.device)

    def forward(self, prompts: Sequence[str]) -> Tensor:
        """Encode a batch of prompts to ``(batch, length, embed_dim)``."""
        if isinstance(prompts, str):
            prompts = [prompts]
        ids = self._batch_ids(prompts)
        x = self.token_emb(ids) + self.pos_emb[:, : ids.shape[1]]
        return self.encoder(x)

    # Convenience alias used throughout the pipeline.
    encode = forward
