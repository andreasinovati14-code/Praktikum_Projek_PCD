
import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEVICE, CHECKPOINT_DIR, IGNORE_INDEX
from src.data.camvid import CamVidDataset
from src.models.segmentation import build_segmentation_model, segmentation_logits
from src.utils import set_seed, save_checkpoint, ensure_dir


def freeze_batchnorm_statistics(model):
    """Membekukan statistik BatchNorm agar aman untuk batch size 1."""
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def main():
    p = argparse.ArgumentParser(
        description="Latih U-Net atau DeepLabV3-MobileNetV3 pada CamVid."
    )

    p.add_argument("--data-root", default="dataset/CamVid")
    p.add_argument("--model", choices=["unet", "deeplabv3"], required=True)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=352)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained-backbone", action="store_true")
    p.add_argument("--output", default=None)

    args = p.parse_args()
    set_seed(args.seed)

    train_ds = CamVidDataset(
        args.data_root, "train", (args.height, args.width)
    )
    val_ds = CamVidDataset(
        args.data_root, "val", (args.height, args.width)
    )

    if train_ds.classes != val_ds.classes:
        raise RuntimeError("Daftar kelas train dan val berbeda.")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(DEVICE.type == "cuda"),
    )

    model = build_segmentation_model(
        args.model,
        len(train_ds.classes),
        args.pretrained_backbone,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    output = args.output or str(
        CHECKPOINT_DIR / f"segmentation_{args.model}.pth"
    )

    ensure_dir(Path(output).parent)

    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        model.train()

        if args.model == "deeplabv3":
            freeze_batchnorm_statistics(model)

        train_total = 0.0

        for images, masks in tqdm(
            train_loader,
            desc=f"Train {epoch}/{args.epochs}",
        ):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = segmentation_logits(model, images)
            loss = criterion(logits, masks)

            loss.backward()
            optimizer.step()

            train_total += loss.item() * images.size(0)

        model.eval()
        val_total = 0.0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                logits = segmentation_logits(model, images)
                loss = criterion(logits, masks)

                val_total += loss.item() * images.size(0)

        train_loss = train_total / len(train_ds)
        val_loss = val_total / len(val_ds)

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_loss:.5f}, "
            f"val_loss={val_loss:.5f}"
        )

        if val_loss < best_val:
            best_val = val_loss

            save_checkpoint(
                output,
                model,
                optimizer,
                epoch,
                {
                    "model": args.model,
                    "num_classes": len(train_ds.classes),
                    "classes": train_ds.classes,
                    "height": args.height,
                    "width": args.width,
                    "val_loss": val_loss,
                    "batchnorm_eval": args.model == "deeplabv3",
                },
            )

            print(f"Checkpoint terbaik diperbarui: {output}")

    print(f"Pelatihan selesai. Checkpoint: {output}")


if __name__ == "__main__":
    main()
