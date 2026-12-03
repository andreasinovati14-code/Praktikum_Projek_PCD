
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEVICE, CHECKPOINT_DIR
from src.data.camvid import CamVidImageDataset
from src.models.dncnn import DnCNN
from src.utils import set_seed, save_checkpoint, ensure_dir


def make_noisy(clean, rng, sigma):
    """Membuat Gaussian noise yang konsisten untuk validasi."""
    clean_np = clean.numpy().transpose(1, 2, 0)
    noise_np = rng.normal(
        0.0, sigma / 255.0, clean_np.shape
    ).astype(np.float32)

    noisy_np = np.clip(clean_np + noise_np, 0.0, 1.0)
    noisy = torch.from_numpy(noisy_np).permute(2, 0, 1)

    return noisy, noisy - clean


def validate(model, loader, criterion, seed):
    model.eval()
    total_loss = 0.0
    total_images = 0

    with torch.no_grad():
        for idx, clean_batch in enumerate(
            tqdm(loader, desc="Validasi", leave=False)
        ):
            clean = clean_batch.to(DEVICE)

            # Validasi menggunakan batch size 1.
            rng = np.random.default_rng(seed + idx)
            sigma = float(rng.uniform(10.0, 50.0))

            noisy, target_noise = make_noisy(
                clean_batch[0], rng, sigma
            )

            noisy = noisy.unsqueeze(0).to(DEVICE)
            target_noise = target_noise.unsqueeze(0).to(DEVICE)

            predicted_noise = model(noisy)
            loss = criterion(predicted_noise, target_noise)

            total_loss += loss.item()
            total_images += 1

    return total_loss / max(total_images, 1)


def main():
    parser = argparse.ArgumentParser(
        description="Pelatihan DnCNN dengan validasi dan best checkpoint."
    )

    parser.add_argument("--data-root", default="dataset/CamVid")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=176)
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--output",
        default=str(CHECKPOINT_DIR / "dncnn_best.pth")
    )
    parser.add_argument(
        "--history",
        default="outputs/tables/dncnn_training_history.csv"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs dan batch-size harus >= 1")

    if args.lr <= 0:
        parser.error("learning rate harus lebih besar dari 0")

    set_seed(args.seed)

    print(f"Device: {DEVICE}")
    print("Menyiapkan dataset...")

    train_ds = CamVidImageDataset(
        args.data_root,
        "train",
        (args.height, args.width),
        args.crop_size
    )

    val_ds = CamVidImageDataset(
        args.data_root,
        "val",
        (args.height, args.width),
        crop_size=0
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=False
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(DEVICE.type == "cuda")
    )

    print(f"Data training: {len(train_ds)} citra")
    print(f"Data validasi: {len(val_ds)} citra")

    model = DnCNN().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    criterion = nn.MSELoss()

    best_path = Path(args.output)
    last_path = best_path.with_name(
        best_path.stem + "_last" + best_path.suffix
    )

    history_path = Path(args.history)
    ensure_dir(best_path.parent)
    ensure_dir(last_path.parent)
    ensure_dir(history_path.parent)

    best_val_loss = float("inf")
    history = []

    print("\nMemulai pelatihan DnCNN...\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0.0
        total_images = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}"
        )

        for clean in progress:
            clean = clean.to(DEVICE)

            sigma = torch.empty(
                (clean.size(0), 1, 1, 1),
                device=DEVICE
            ).uniform_(10.0 / 255.0, 50.0 / 255.0)

            noisy = torch.clamp(
                clean + torch.randn_like(clean) * sigma,
                0.0,
                1.0
            )

            target_noise = noisy - clean
            predicted_noise = model(noisy)

            loss = criterion(predicted_noise, target_noise)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_train_loss += loss.item() * clean.size(0)
            total_images += clean.size(0)

            progress.set_postfix(
                loss=f"{loss.item():.6f}"
            )

        train_loss = total_train_loss / max(total_images, 1)

        val_loss = validate(
            model,
            val_loader,
            criterion,
            args.seed + 10000
        )

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        improved = val_loss < best_val_loss

        if improved:
            best_val_loss = val_loss

            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                {
                    "architecture": "DnCNN-RGB",
                    "train_mse": train_loss,
                    "val_mse": val_loss,
                    "best_epoch": epoch,
                    "learning_rate": current_lr
                }
            )

        save_checkpoint(
            last_path,
            model,
            optimizer,
            epoch,
            {
                "architecture": "DnCNN-RGB",
                "train_mse": train_loss,
                "val_mse": val_loss,
                "best_val_mse": best_val_loss,
                "learning_rate": current_lr
            }
        )

        record = {
            "epoch": epoch,
            "train_mse": train_loss,
            "val_mse": val_loss,
            "learning_rate": current_lr,
            "best_checkpoint": improved
        }

        history.append(record)

        print(
            f"\nEpoch {epoch}/{args.epochs}"
            f" | train_mse={train_loss:.6f}"
            f" | val_mse={val_loss:.6f}"
            f" | lr={current_lr:.7f}"
        )

        if improved:
            print("Checkpoint terbaik diperbarui.")

    with history_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_mse",
                "val_mse",
                "learning_rate",
                "best_checkpoint"
            ]
        )
        writer.writeheader()
        writer.writerows(history)

    print("\nPelatihan selesai.")
    print(f"Best checkpoint : {best_path}")
    print(f"Last checkpoint : {last_path}")
    print(f"Best validation : {best_val_loss:.6f}")
    print(f"Riwayat training: {history_path}")


if __name__ == "__main__":
    main()
