"""Small causal byte Transformer for CPU-first language-model experiments.

This is a genuine autoregressive neural decoder. It is intentionally compact;
it does not inherit the capabilities of a large pretrained model.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class CausalByteTransformerConfig:
    vocab_size: int = 256
    sequence_length: int = 128
    width: int = 96
    heads: int = 4
    layers: int = 2
    feedforward_multiplier: int = 4

    def validate(self) -> None:
        if self.vocab_size != 256:
            raise ValueError("the initial tokenizer is exactly byte-level (256 symbols)")
        if self.sequence_length < 8:
            raise ValueError("sequence_length must be at least 8")
        if self.width < 16 or self.width % self.heads:
            raise ValueError("width must be >=16 and divisible by heads")
        if self.heads < 1 or self.layers < 1 or self.feedforward_multiplier < 1:
            raise ValueError("heads, layers and feedforward_multiplier must be positive")


class CausalSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, width * 3, bias=True)
        self.projection = nn.Linear(width, width, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_width)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_width)
        future = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(future, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        attended = (weights @ v).transpose(1, 2).contiguous().view(batch, length, width)
        return self.projection(attended)


class DecoderBlock(nn.Module):
    def __init__(self, config: CausalByteTransformerConfig) -> None:
        super().__init__()
        width = config.width
        self.attention_norm = nn.LayerNorm(width)
        self.attention = CausalSelfAttention(width, config.heads)
        self.feedforward_norm = nn.LayerNorm(width)
        hidden = width * config.feedforward_multiplier
        self.feedforward = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.feedforward(self.feedforward_norm(x))


class CausalByteTransformer(nn.Module):
    """Autoregressive byte model with a strictly causal attention mask."""

    def __init__(self, config: CausalByteTransformerConfig | None = None) -> None:
        super().__init__()
        self.config = config or CausalByteTransformerConfig()
        self.config.validate()
        self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.width)
        self.position_embedding = nn.Embedding(
            self.config.sequence_length, self.config.width
        )
        self.blocks = nn.ModuleList(
            [DecoderBlock(self.config) for _ in range(self.config.layers)]
        )
        self.final_norm = nn.LayerNorm(self.config.width)
        self.output = nn.Linear(self.config.width, self.config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        batch, length = token_ids.shape
        if length < 1 or length > self.config.sequence_length:
            raise ValueError("input sequence exceeds configured sequence_length")
        positions = torch.arange(length, device=token_ids.device).unsqueeze(0)
        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.output(self.final_norm(x))

    @torch.inference_mode()
    def generate(
        self,
        prompt: bytes,
        *,
        max_new_bytes: int = 128,
        temperature: float = 0.0,
        top_k: int = 32,
    ) -> bytes:
        if not isinstance(prompt, bytes):
            raise TypeError("prompt must be bytes")
        if not 0 <= max_new_bytes <= 4096:
            raise ValueError("max_new_bytes must be in [0, 4096]")
        if temperature < 0 or not math.isfinite(temperature):
            raise ValueError("temperature must be finite and non-negative")
        if top_k < 1 or top_k > self.config.vocab_size:
            raise ValueError("top_k must be in [1, 256]")
        device = next(self.parameters()).device
        generated = list(prompt)
        for _ in range(max_new_bytes):
            context = generated[-self.config.sequence_length:]
            if not context:
                context = [10]
            ids = torch.tensor([context], dtype=torch.long, device=device)
            logits = self(ids)[0, -1].float()
            if temperature == 0:
                next_byte = int(torch.argmax(logits).item())
            else:
                values, indices = torch.topk(logits, k=top_k)
                probabilities = torch.softmax(values / temperature, dim=-1)
                selected = torch.multinomial(probabilities, num_samples=1)
                next_byte = int(indices[selected].item())
            generated.append(next_byte)
        return bytes(generated[len(prompt):])

    def architecture_manifest(self) -> dict:
        return {
            "architecture": "causal_byte_transformer_v1",
            "config": asdict(self.config),
            "parameter_count": sum(parameter.numel() for parameter in self.parameters()),
            "tokenizer": "raw_utf8_bytes_0_to_255",
            "attention": "strictly_causal_scaled_dot_product",
            "generation": "autoregressive_next_byte",
        }
