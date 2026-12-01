# src/rocov2clip/evaluate.py
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from rocov2clip.config import load_config
from rocov2clip.data import (
    RocoDataset,
    build_transforms,
    load_roco_split,
    make_collate_fn,
)
from rocov2clip.metrics import recall_at_k
from rocov2clip.model import MedCLIP


@torch.no_grad()
def evaluate(
    model: MedCLIP,
    loader: DataLoader,
    device: torch.device,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:

    if device.type == "cuda":
        torch.cuda.empty_cache()

    model.eval()
    imgs, txts = [], []
    use_amp = device.type == "cuda"
    for b in loader:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            img_emb = model.encode_image(b["images"].to(device, non_blocking=True)).float()
            txt_emb = model.encode_text(
                b["input_ids"].to(device, non_blocking=True),
                b["attention_mask"].to(device, non_blocking=True),
            ).float()
        imgs.append(img_emb)
        txts.append(txt_emb)

    img = torch.cat(imgs)
    txt = torch.cat(txts)
    sim = img @ txt.t()

    out: dict[str, float] = {}
    for prefix, s in (("i2t", sim), ("t2i", sim.t())):
        res = recall_at_k(s, ks=ks)
        for metric_name, val in res.items():
            out[f"{prefix}_{metric_name}"] = val
    out["rsum"] = sum(v for k, v in out.items() if "R@" in k)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate RocoCLIP checkpoint")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--split", type=str, default="test", choices=["validation", "test"])
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config override")
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    parser.add_argument("--data-dir", dest="data_dir", type=str, default=None)
    parser.add_argument("--out-json", dest="out_json", type=str, default=None)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg_dict = ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {}
    cfg = load_config(
        args.config,
        {
            **cfg_dict,
            "batch_size": args.batch_size,
            "data_dir": args.data_dir,
        },
    )

    model = MedCLIP(
        embed_dim=cfg.embed_dim,
        grad_ckpt=False,
        local_files_only=cfg.local_files_only,
    ).to(device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)

    _, eval_tf = build_transforms(image_size=cfg.image_size)

    dataset = RocoDataset(
        load_roco_split(cfg.data_dir, args.split),
        eval_tf,
    )

    collate = make_collate_fn(model.text.tokenizer, max_length=cfg.max_length)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    metrics = evaluate(model, loader, device)
    print(json.dumps(metrics, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
