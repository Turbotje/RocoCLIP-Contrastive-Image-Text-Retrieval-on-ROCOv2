# src/rocov2clip/models.py

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from rocov2clip.text_encoder import TextEncoder
from rocov2clip.vision_encoder import VisionEncoder


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.fc = nn.Sequential(nn.GELU(), nn.Linear(out_dim, out_dim), nn.Dropout(dropout))
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.proj(x)
        return self.norm(p + self.fc(p))


class MedCLIP(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        grad_ckpt: bool = True,
        vision_encoder: Any = None,
        text_encoder: Any = None,
        pretrained: bool = True,
        local_files_only: bool = True,
    ) -> None:
        super().__init__()
        self.vision = vision_encoder or VisionEncoder(pretrained=pretrained, grad_ckpt=grad_ckpt)
        self.text = text_encoder or TextEncoder(
            grad_ckpt=grad_ckpt, local_files_only=local_files_only
        )
        self.img_proj = ProjectionHead(self.vision.output_dim, embed_dim)
        self.txt_proj = ProjectionHead(self.text.output_dim, embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.img_proj(self.vision(images)), dim=-1)

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.txt_proj(self.text(input_ids, attention_mask)), dim=-1)

    def forward(
        self, images: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img = self.encode_image(images)
        txt = self.encode_text(input_ids, attention_mask)
        scale = self.logit_scale.exp().clamp(max=100)
        return img, txt, scale
