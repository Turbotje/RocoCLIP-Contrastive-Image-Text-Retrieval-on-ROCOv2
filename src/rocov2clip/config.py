# src/rocov2clip/config.py

import argparse
import json
import math
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml


@dataclass
class Cfg:
    seed: int = 42
    epochs: int = 3
    batch_size: int = 128
    lr_backbone: float = 1e-5
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.05
    max_grad_norm: float = 1.0
    embed_dim: int = 256
    image_size: int = 224
    max_length: int = 96
    num_workers: int = 4
    log_every: int = 20
    data_dir: str = "data"
    out_dir: str = "runs/baseline"
    resume: str | None = None
    local_files_only: bool = True


def get_git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return None


def load_config(config_path: str | None = None, overrides: dict | None = None) -> Cfg:
    data = {}
    if config_path:
        loaded = yaml.safe_load(Path(config_path).read_text()) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config at {config_path} must be a YAML mapping")
        data.update(loaded)
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                data[k] = v
    return Cfg(**data)


def save_resolved_config(cfg: Cfg, out_dir: Path) -> None:
    payload = asdict(cfg)
    payload["git_commit"] = get_git_commit()
    (out_dir / "config.json").write_text(json.dumps(payload, indent=2))


def parse_cli_args(argv: list[str] | None = None) -> Cfg:
    parser = argparse.ArgumentParser(description="RocoCLIP training configuration")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=None)
    parser.add_argument("--lr-backbone", dest="lr_backbone", type=float, default=None)
    parser.add_argument("--lr-head", dest="lr_head", type=float, default=None)
    parser.add_argument("--max-length", dest="max_length", type=int, default=None)
    parser.add_argument("--num-workers", dest="num_workers", type=int, default=None)
    parser.add_argument("--data-dir", dest="data_dir", type=str, default=None)
    parser.add_argument("--out-dir", dest="out_dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args(argv)
    overrides = {k: v for k, v in vars(args).items() if k != "config"}
    return load_config(args.config, overrides)


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build_optimizer(model: torch.nn.Module, cfg: Cfg) -> torch.optim.Optimizer:
    bb_ids = {id(p) for p in [*model.vision.parameters(), *model.text.parameters()]}
    groups = []
    for is_bb in (True, False):
        for decay in (True, False):
            params = [
                p
                for p in model.parameters()
                if p.requires_grad
                and (id(p) in bb_ids) == is_bb
                and (p.ndim >= 2) == decay
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": cfg.lr_backbone if is_bb else cfg.lr_head,
                        "weight_decay": cfg.weight_decay if decay else 0.0,
                        "name": f"{'backbone' if is_bb else 'head'}_{'decay' if decay else 'nodecay'}",
                    }
                )
    return torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)


def build_scheduler(
    opt: torch.optim.Optimizer, total_steps: int, warmup_frac: float
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(1, int(total_steps * warmup_frac))

    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, fn)