
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from rocov2clip.config import (
    build_optimizer,
    build_scheduler,
    parse_cli_args,
    save_resolved_config,
    set_seed,
)
from rocov2clip.data import (
    RocoDataset,
    build_transforms,
    load_roco_split,
    make_collate_fn,
)
from rocov2clip.evaluate import evaluate
from rocov2clip.losses import clip_loss
from rocov2clip.model import MedCLIP


def train(
    cfg,
    model: MedCLIP,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> None:

    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    amp_dtype = (torch.bfloat16                # Entrainé avec 8go de vram mais un gros batch size pour la loss donc on réduit la précision
        if use_amp and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp and amp_dtype == torch.float16,
    )

    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_resolved_config(cfg, out)

    writer = SummaryWriter(log_dir=str(out))

    model = model.to(device)

    optimizer = build_optimizer(model, cfg)
    total_steps = cfg.epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps, cfg.warmup_frac)

    start_epoch = 0
    step = 0
    best = -1.0

    if cfg.resume:                                               # last.pt dans runs/baseline
        checkpoint = torch.load(cfg.resume, map_location=device)

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["opt"])
        scheduler.load_state_dict(checkpoint["sched"])

        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"] + 1
        step = checkpoint["step"]
        best = checkpoint["best"]

        print(
            f"Resuming from {cfg.resume} | "
            f"epoch={start_epoch} | step={step} | best_rsum={best:.3f}"
        )

    print(f"Device: {device}")
    if use_amp:
        print(f"Mixed precision: {amp_dtype}")

    try:
        for epoch in range(start_epoch, cfg.epochs):
            model.train()
            t0 = time.time()

            running_loss = 0.0

            for batch in train_loader:
                images = batch["images"].to(device, non_blocking=True)
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(
                    device, non_blocking=True
                )

                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    img_emb, txt_emb, scale = model(
                        images,
                        input_ids,
                        attention_mask,
                    )

                loss = clip_loss(
                    img_emb.float(),
                    txt_emb.float(),
                    scale.float(),
                )

                # Backpropagation and gradient clipping.
                old_scale = scaler.get_scale()

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    cfg.max_grad_norm,
                )

                scaler.step(optimizer)
                scaler.update()

                # Do not advance the scheduler if GradScaler skipped the step.
                if scaler.get_scale() >= old_scale:
                    scheduler.step()

                with torch.no_grad():
                    model.logit_scale.clamp_(0, math.log(100))

                running_loss += loss.item()

                # Training metrics and TensorBoard logging.
                if step % cfg.log_every == 0:
                    with torch.no_grad():
                        targets = torch.arange(
                            len(img_emb),
                            device=device,
                        )

                        similarities = img_emb.float() @ txt_emb.float().T

                        accuracy = (
                            similarities.argmax(dim=1) == targets
                        ).float().mean().item()

                    writer.add_scalar("train/loss", loss.item(), step)
                    writer.add_scalar(
                        "train/in_batch_i2t_acc", accuracy, step
                    )
                    writer.add_scalar(
                        "train/grad_norm", grad_norm.item(), step
                    )
                    writer.add_scalar(
                        "train/logit_scale",
                        model.logit_scale.exp().item(),
                        step,
                    )
                    writer.add_scalar(
                        "lr/backbone",
                        optimizer.param_groups[0]["lr"],
                        step,
                    )
                    writer.add_scalar(
                        "lr/head",
                        optimizer.param_groups[-1]["lr"],
                        step,
                    )

                    print(
                        f"Epoch {epoch + 1}/{cfg.epochs} | "
                        f"step {step}/{total_steps} | "
                        f"loss {loss.item():.4f} | "
                        f"i2t_acc {accuracy:.3f} | "
                        f"scale {model.logit_scale.exp().item():.1f}"
                    )

                step += 1

            # End-of-epoch validation.
            val_metrics = evaluate(model, val_loader, device)

            for name, value in val_metrics.items():
                writer.add_scalar(f"val/{name}", value, epoch)

            epoch_time = time.time() - t0
            mean_loss = running_loss / max(1, len(train_loader))

            print(
                f"\n== Epoch {epoch + 1}/{cfg.epochs} "
                f"({epoch_time:.0f}s) ==\n"
                f"Train loss: {mean_loss:.4f}\n"
                f"Validation: "
                f"{ {k: round(v, 4) for k, v in val_metrics.items()} }\n"
            )

            # Save best model according to validation Rsum.
            if val_metrics["rsum"] > best:
                best = val_metrics["rsum"]

                torch.save(
                    {
                        "model": model.state_dict(),
                        "cfg": vars(cfg) if not hasattr(cfg, "__dataclass_fields__")
                        else __import__("dataclasses").asdict(cfg),
                        "metrics": val_metrics,
                        "epoch": epoch,
                    },
                    out / "best.pt",
                )

                print(f"New best checkpoint: Rsum={best:.4f}")

            # Save full training state for resuming.
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": optimizer.state_dict(),
                    "sched": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "step": step,
                    "best": best,
                    "cfg": (
                        vars(cfg)
                        if not hasattr(cfg, "__dataclass_fields__")
                        else __import__("dataclasses").asdict(cfg)
                    ),
                },
                out / "last.pt",
            )

            # Append validation metrics to history.
            with open(out / "val_history.jsonl", "a", encoding="utf-8") as f:
                f.write(
                    json.dumps({"epoch": epoch, **val_metrics}) + "\n"
                )

            writer.flush()

    finally:
        writer.close()

    print(f"Training finished. Best validation Rsum: {best:.4f}")


def main(argv: list[str] | None = None) -> None:
    cfg = parse_cli_args(argv)

    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Initialize model first: its tokenizer is used by the collate function.
    model = MedCLIP(
        embed_dim=cfg.embed_dim,
        grad_ckpt=True,
        local_files_only=cfg.local_files_only,
    )


    train_tf, eval_tf = build_transforms(image_size=cfg.image_size)

    train_dataset = RocoDataset(load_roco_split(cfg.data_dir, "train"), train_tf,)

    val_dataset = RocoDataset(load_roco_split(cfg.data_dir, "validation"), eval_tf,)

    collate_fn = make_collate_fn(model.text.tokenizer, max_length=cfg.max_length,)

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
        collate_fn=collate_fn, pin_memory=(device.type == "cuda"), drop_last=True, persistent_workers=(cfg.num_workers > 0),)

    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
        collate_fn=collate_fn, pin_memory=(device.type == "cuda"), drop_last=False, persistent_workers=(cfg.num_workers > 0),)


    print(f"Training batches per epoch: {len(train_loader)}")

    train(cfg, model, train_loader, val_loader)


if __name__ == "__main__":
    main()
