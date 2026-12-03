
import argparse
import sys
import time
from pathlib import Path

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
    tp = np.diag(confusion).astype(np.float64)
    gt = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)

    union = gt + predicted - tp
    denominator = gt + predicted

    iou = np.divide(
        tp,
        union,
        out=np.full_like(tp, np.nan),
        where=union > 0
    )

    dice = np.divide(
        2 * tp,
        denominator,
        out=np.full_like(tp, np.nan),
        where=denominator > 0
    )

    valid_classes = gt > 0
    total_pixels = gt.sum()

    summary = {
        "model": model_name,
        "variant": variant,
        "pixel_accuracy": (
            tp.sum() / total_pixels
            if total_pixels > 0 else np.nan
        ),
        "mIoU": (
            np.nanmean(iou[valid_classes])
            if valid_classes.any() else np.nan
        ),
        "Dice": (
            np.nanmean(dice[valid_classes])
            if valid_classes.any() else np.nan
        ),
    }

    per_class = []

    for i, class_name in enumerate(classes):
        per_class.append({
            "model": model_name,
            "variant": variant,
            "class_id": i,
            "class_name": class_name,
            "ground_truth_pixels": int(gt[i]),
            "predicted_pixels": int(predicted[i]),
            "IoU": iou[i],
            "Dice": dice[i],
        })

    return summary, per_class


def main():
    parser = argparse.ArgumentParser(
        description="Evaluasi final segmentasi dengan noise deterministik."
    )

    parser.add_argument("--data-root", default="dataset/CamVid")
    parser.add_argument("--split", default="test")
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
        default="outputs/tables/final"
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

    output_dir = Path(args.output)
    ensure_dir(output_dir)

    print("Device:", DEVICE)
    print("Jumlah kelas:", num_classes)
    print("Jumlah citra:", min(len(dataset), args.limit))

    # Load DnCNN.
    dncnn = DnCNN().to(DEVICE).eval()

    load_checkpoint(
        args.dncnn_checkpoint,
        dncnn,
        map_location=DEVICE
    )

    # Load segmentation models.
    models = {}

    checkpoints = {
        "unet": args.unet_checkpoint,
        "deeplabv3": args.deeplab_checkpoint,
    }

    for name, checkpoint in checkpoints.items():
        model = build_segmentation_model(
            name, num_classes
        ).to(DEVICE).eval()

        load_checkpoint(
            checkpoint,
            model,
            map_location=DEVICE
        )

        models[name] = model

    variants = ["clean", "noisy", "dncnn_restored"]

    confusions = {
        name: {
            variant: np.zeros(
                (num_classes, num_classes),
                dtype=np.int64
            )
            for variant in variants
        }
        for name in models
    }

    timings = {
        name: {variant: [] for variant in variants}
        for name in models
    }

    for idx in tqdm(
        range(min(len(dataset), args.limit)),
        desc="Evaluasi final"
    ):
        clean, target = dataset[idx]

        clean_batch = clean.unsqueeze(0).to(DEVICE)
        target_np = target.numpy()

        rng = np.random.default_rng(args.seed + idx)

        noise_array = rng.normal(
            0,
            args.noise_sigma / 255.0,
            size=clean.shape
        ).astype(np.float32)

        noise = torch.from_numpy(
            noise_array
        ).unsqueeze(0).to(DEVICE)

        noisy = torch.clamp(
            clean_batch + noise, 0, 1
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

                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()

                start = time.perf_counter()

                with torch.no_grad():
                    logits = segmentation_logits(model, image)
                    prediction = logits.argmax(dim=1)[0].cpu().numpy()

                if DEVICE.type == "cuda":
                    torch.cuda.synchronize()

                elapsed = (
                    time.perf_counter() - start
                ) * 1000

                timings[model_name][variant].append(elapsed)

                update_confusion(
                    confusions[model_name][variant],
                    prediction,
                    target_np,
                    num_classes
                )

    summary_rows = []
    class_rows = []

    for model_name in models:
        for variant in variants:
            summary, per_class = calculate_metrics(
                confusions[model_name][variant],
                classes,
                model_name,
                variant
            )

            summary["time_ms_mean"] = np.mean(
                timings[model_name][variant]
            )

            summary_rows.append(summary)
            class_rows.extend(per_class)

            pd.DataFrame(
                confusions[model_name][variant],
                index=classes,
                columns=classes
            ).to_csv(
                output_dir /
                f"confusion_{model_name}_{variant}.csv"
            )

    summary_df = pd.DataFrame(summary_rows)
    class_df = pd.DataFrame(class_rows)

    summary_df.to_csv(
        output_dir / "global_summary.csv",
        index=False
    )

    class_df.to_csv(
        output_dir / "per_class_metrics.csv",
        index=False
    )

    print("\n=== FINAL GLOBAL SUMMARY ===")
    print(summary_df.to_string(index=False))

    print("\nFile tersimpan di:", output_dir)


if __name__ == "__main__":
    main()
