
# src/models/vision_encoder.py


import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from torchvision.models import ViT_B_16_Weights, vit_b_16


class VisionEncoder(nn.Module):
    def __init__(self, pretrained=True, grad_ckpt=False):
        super().__init__()
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = vit_b_16(weights=weights)
        self.backbone.heads = nn.Identity()
        self.output_dim = 768
        self.grad_ckpt = grad_ckpt

    def forward(self, images):
        b = self.backbone
        x = b._process_input(images)
        x = torch.cat([b.class_token.expand(x.shape[0], -1, -1), x], dim=1)
        x = b.encoder.dropout(x + b.encoder.pos_embedding)
        for layer in b.encoder.layers:
            if self.grad_ckpt and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        x = b.encoder.ln(x)
        return x[:, 0]