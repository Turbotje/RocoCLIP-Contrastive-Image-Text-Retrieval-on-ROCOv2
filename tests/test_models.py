import pytest
import torch
import torch.nn as nn

from rocov2clip.model import MedCLIP, ProjectionHead


class _DummyVisionEncoder(nn.Module):
    def __init__(self, out_dim: int = 32) -> None:
        super().__init__()
        self.output_dim = out_dim
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Linear(3, out_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # images: [B, C, H, W] -> mean over spatial dims then project
        pooled = self.pool(images).flatten(1)
        return self.proj(pooled)


class _DummyTextEncoder(nn.Module):
    def __init__(self, out_dim: int = 32) -> None:
        super().__init__()
        self.output_dim = out_dim
        self.emb = nn.Embedding(128, out_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        masked = self.emb(input_ids) * attention_mask.unsqueeze(-1).float()
        denom = attention_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        return masked.sum(dim=1) / denom


def test_projection_head_shape() -> None:
    head = ProjectionHead(in_dim=768, out_dim=256)
    x = torch.randn(4, 768)
    out = head(x)
    assert out.shape == (4, 256)


def test_medclip_forward_unit_norm_with_injected_encoders() -> None:
    model = MedCLIP(
        embed_dim=64,
        grad_ckpt=False,
        vision_encoder=_DummyVisionEncoder(out_dim=32),
        text_encoder=_DummyTextEncoder(out_dim=32),
    )
    images = torch.randn(4, 3, 224, 224)
    input_ids = torch.randint(0, 100, (4, 16))
    attention_mask = torch.ones(4, 16, dtype=torch.long)

    img_emb, txt_emb, scale = model(images, input_ids, attention_mask)
    assert img_emb.shape == (4, 64)
    assert txt_emb.shape == (4, 64)
    assert torch.allclose(img_emb.norm(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(txt_emb.norm(dim=-1), torch.ones(4), atol=1e-4)
    assert scale.item() > 0


@pytest.mark.slow
def test_medclip_pretrained_offline_smoke() -> None:
    model = MedCLIP(embed_dim=256, grad_ckpt=False, local_files_only=True)
    images = torch.randn(2, 3, 224, 224)
    tok = model.text.tokenizer(
        ["chest radiograph", "chest CT scan"], padding=True, return_tensors="pt"
    )
    img_emb, txt_emb, _ = model(images, tok["input_ids"], tok["attention_mask"])
    assert img_emb.shape == (2, 256)
    assert txt_emb.shape == (2, 256)
