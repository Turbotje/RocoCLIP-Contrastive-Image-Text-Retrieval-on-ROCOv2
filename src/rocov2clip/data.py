# src/rocov2clip/data.py
import glob
import io
from pathlib import Path
from typing import Any

import torch
import torchvision.transforms.functional as TF
from datasets import load_dataset
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# Pour normaliser les batchs comme ImageNet (données d'entrainement ViTb16)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PadToSquare:
    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        s = max(w, h)
        pad_l, pad_t = (s - w) // 2, (s - h) // 2
        return TF.pad(img, [pad_l, pad_t, s - w - pad_l, s - h - pad_t], fill=0)


def build_transforms(image_size: int = 224) -> tuple[T.Compose, T.Compose]:
    train_tf = T.Compose(
        [
            PadToSquare(),
            T.RandomResizedCrop(
                image_size, scale=(0.7, 1.0), ratio=(0.9, 1.1)
            ),  # Augmentation par crops
            T.ColorJitter(
                brightness=0.2, contrast=0.2
            ),  # pas forcément pertinent avec des images à contraste speciaux comme les X-ray ..., à tester sans
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_tf = T.Compose(
        [
            PadToSquare(),
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def load_roco_split(data_dir: str | Path, split: str) -> Any:
    pattern = str(Path(data_dir) / f"{split}*.parquet")
    files = sorted(glob.glob(pattern))
    return load_dataset("parquet", data_files=files, split="train")


class RocoDataset(Dataset):
    def __init__(self, hf_ds: Any, transform: Any) -> None:
        self.ds = hf_ds
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.ds[idx]
        img = row["image"]
        if not isinstance(img, Image.Image):
            img = Image.open(io.BytesIO(img["bytes"]))
        img = img.convert("RGB")
        return {
            "image": self.transform(img),
            "caption": row["caption"],
            "image_id": row["image_id"],
        }


def make_collate_fn(tokenizer: Any, max_length: int = 96) -> Any:
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        images = torch.stack([b["image"] for b in batch])
        tok = tokenizer(
            [b["caption"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "images": images,
            "input_ids": tok["input_ids"],
            "attention_mask": tok["attention_mask"],
            "image_ids": [b["image_id"] for b in batch],
        }

    return collate


def build_dataloader(
    dataset: Dataset,
    collate_fn: Any,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
    )
