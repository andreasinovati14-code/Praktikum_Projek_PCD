
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEVICE, IGNORE_INDEX
from src.data.camvid import CamVidDataset
from src.models.dncnn import DnCNN
from src.models.segmentation import (
    build_segmentation_model,
    segmentation_logits,
)
from src.utils import load_checkpoint, ensure_dir


def update_confusion(confusion, prediction, target, num_classes):
    """Akumulasi confusion matrix berdasarkan seluruh piksel."""
    pred = prediction.reshape(-1).astype(np.int64)
    true = target.reshape(-1).astype(np.int64)

    valid = (
        (true != IGNORE_INDEX)
        & (true >= 0)
        & (true < num_classes)
    )

    pred = pred[valid]
    true = true[valid]

    encoded = true * num_classes + np.clip(
        pred, 0, num_classes - 1
    )

    confusion += np.bincount(
        encoded,
        minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)


def calculate_metrics(confusion, classes, model_name, variant):
    """Menghitung metrik per kelas dari confusion matrix."""
    tp = np.diag(confusion).astype(np.float64)
    gt = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)

    union = gt + predicted - tp
    denominator_dice = gt + predicted

    iou = np.divide(
        tp,
        union,
        out=np.full_like(tp, np.nan),
        where=union > 0
    )

    dice = np.divide(
        2 * tp,
        denominator_dice,
        out=np.full_like(tp, np.nan),
        where=denominator_dice > 0
    )

    rows = []

    for i, class_name in enumerate(classes):
        rows.append({
            "model": model_name,
            "variant": variant,
            "class_id": i,
            "class_name": class_name,
            "ground_truth_pixels": int(gt[i]),
            "predicted_pixels": int(predicted[i]),
            "true_positive": int(tp[i]),
            "IoU": iou[i],
            "Dice": dice[i],
        })

    valid_classes = gt > 0
    total_pixels = gt.sum()

    summary = {
        "model": model_name,
        "variant": variant,
        "pixel_accuracy": (
            tp.sum() / total_pixels if total_pixels > 0 else np.nan
        ),
        "mIoU_global": (
            np.nanmean(iou[valid_classes])
            if valid_classes.any() else np.nan
        ),
        "Dice_global": (
            np.nanmean(dice[valid_classes])
            if valid_classes.any() else np.nan
        ),
    }

    return rows, summary


def save_confusion_plot(confusion, classes, save_path, title):
    """Menyimpan visualisasi confusion matrix."""
    row_sums = confusion.sum(axis=1, keepdims=True)

    normalized = np.divide(
        confusion,
        row_sums,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_sums > 0
    )

    fig, ax = plt.subplots(figsize=(16, 14))

    image = ax.imshow(
        normalized,
        interpolation="nearest",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    positions = np.arange(len(classes))

    ax.set(
        xticks=positions,
        yticks=positions,
        xticklabels=classes,
        yticklabels=classes,
        xlabel="Predicted Class",
        ylabel="Ground Truth Class",
        title=title,
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=90,
        fontsize=6
    )
    plt.setp(
        ax.get_yticklabels(),
        fontsize=6
    )

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluasi IoU, Dice, dan confusion matrix per kelas CamVid."
    )

    parser.add_argument("--data-root", default="dataset/CamVid")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--limit", type=int, default=171)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=176)
    parser.add_argument("--noise-sigma", type=float, default=25)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--dncnn-checkpoint",
        default="outputs/checkpoints/dncnn_best.pth"
    )
    parser.add_argument(
        "--unet-checkpoint",
        default="outputs/checkpoints/unet_best.pth"
    )
    parser.add_argument(
        "--deeplab-checkpoint",
        default="outputs/checkpoints/deeplabv3_best.pth"
    )
    parser.add_argument(
        "--output",
        default="outputs/tables/per_class"
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    dataset = CamVidDataset(
        args.data_root,
        split=args.split,
        size=(args.height, args.width)
    )

    classes = dataset.classes
    num_classes = len(classes)

    print(f"Device: {DEVICE}")
    print(f"Jumlah kelas: {num_classes}")
    print(f"Jumlah citra: {min(len(dataset), args.limit)}")

    output_dir = Path(args.output)
    ensure_dir(output_dir)

    # Muat DnCNN.
    dncnn = DnCNN().to(DEVICE).eval()

    load_checkpoint(
        args.dncnn_checkpoint,
        dncnn,
        map_location=DEVICE
    )

    # Muat kedua model segmentasi.
    models = {}

    checkpoints = {
        "unet": args.unet_checkpoint,
        "deeplabv3": args.deeplab_checkpoint,
    }

    for model_name, checkpoint in checkpoints.items():
        model = build_segmentation_model(
            model_name,
            num_classes
        ).to(DEVICE).eval()

        load_checkpoint(
            checkpoint,
            model,
            map_location=DEVICE
        )

        models[model_name] = model

    variants = ["clean", "noisy", "dncnn_restored"]

    confusions = {
        model_name: {
            variant: np.zeros(
                (num_classes, num_classes),
                dtype=np.int64
            )
            for variant in variants
        }
        for model_name in models
    }

    # Evaluasi semua citra dengan noise yang konsisten.
    for idx in tqdm(
        range(min(len(dataset), args.limit)),
        desc="Evaluasi per kelas"
    ):
        clean, target = dataset[idx]

        clean_batch = clean.unsqueeze(0).to(DEVICE)
        target_np = target.numpy()

        # Noise deterministik: sama untuk kedua model.
        rng = np.random.default_rng(args.seed + idx)

        noise_array = rng.normal(
            0,
            args.noise_sigma / 255.0,
            size=clean.shape
        ).astype(np.float32)

        noise = torch.from_numpy(noise_array).unsqueeze(0).to(DEVICE)

        noisy = torch.clamp(
            clean_batch + noise,
            0.0,
            1.0
        )

        with torch.no_grad():
            restored = dncnn.denoise(noisy)

        images = {
            "clean": clean_batch,
            "noisy": noisy,
            "dncnn_restored": restored,
        }

        for model_name, model in models.items():
            for variant, image in images.items():
                with torch.no_grad():
                    logits = segmentation_logits(model, image)
                    prediction = logits.argmax(dim=1)[0].cpu().numpy()

                update_confusion(
                    confusions[model_name][variant],
                    prediction,
                    target_np,
                    num_classes
                )

    # Hitung dan simpan metrik.
    all_rows = []
    summary_rows = []

    for model_name in models:
        for variant in variants:
            confusion = confusions[model_name][variant]

            rows, summary = calculate_metrics(
                confusion,
                classes,
                model_name,
                variant
            )

            all_rows.extend(rows)
            summary_rows.append(summary)

            # Simpan confusion matrix mentah.
            confusion_df = pd.DataFrame(
                confusion,
                index=classes,
                columns=classes
            )

            confusion_df.to_csv(
                output_dir / f"confusion_{model_name}_{variant}.csv"
            )

            # Simpan confusion matrix visual.
            save_confusion_plot(
                confusion,
                classes,
                output_dir / f"confusion_{model_name}_{variant}.png",
                f"{model_name.upper()} - {variant}"
            )

    per_class_df = pd.DataFrame(all_rows)
    summary_df = pd.DataFrame(summary_rows)

    per_class_df.to_csv(
        output_dir / "per_class_metrics.csv",
        index=False
    )

    summary_df.to_csv(
        output_dir / "global_summary.csv",
        index=False
    )

    print("\n=== GLOBAL SUMMARY ===")
    print(summary_df.to_string(index=False))

    print("\n=== PER CLASS METRICS ===")
    print(
        per_class_df[
            ["model", "variant", "class_name", "IoU", "Dice"]
        ].to_string(index=False)
    )

    print(f"\nSeluruh hasil tersimpan di: {output_dir}")


if __name__ == "__main__":
    main()
