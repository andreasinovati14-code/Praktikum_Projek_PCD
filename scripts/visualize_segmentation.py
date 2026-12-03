
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEVICE, IGNORE_INDEX
from src.data.camvid import CamVidDataset
from src.models.dncnn import DnCNN
from src.models.segmentation import (
    build_segmentation_model,
    segmentation_logits,
)
from src.utils import load_checkpoint, ensure_dir


def colorize_mask(mask, palette):
    """Mengubah ID kelas menjadi citra RGB berdasarkan class_dict."""
    h, w = mask.shape
    output = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, color in enumerate(palette):
        output[mask == class_id] = color

    output[mask == IGNORE_INDEX] = (0, 0, 0)
    return output


def predict_mask(model, image):
    """Menghasilkan prediksi segmentasi."""
    with torch.no_grad():
        logits = segmentation_logits(model, image)
        prediction = logits.argmax(dim=1)

    return prediction[0].cpu().numpy()


def main():
    parser = argparse.ArgumentParser(
        description="Visualisasi perbandingan restorasi dan segmentasi CamVid."
    )

    parser.add_argument("--data-root", default="dataset/CamVid")
    parser.add_argument(
        "--unet-checkpoint",
        default="outputs/checkpoints/unet_best.pth"
    )
    parser.add_argument(
        "--deeplab-checkpoint",
        default="outputs/checkpoints/deeplabv3_best.pth"
    )
    parser.add_argument(
        "--dncnn-checkpoint",
        default="outputs/checkpoints/dncnn_best.pth"
    )
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=176)
    parser.add_argument("--noise-sigma", type=float, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--indices",
        nargs="+",
        type=int,
        default=[0, 50, 100, 150, 170]
    )
    parser.add_argument(
        "--output",
        default="outputs/figures/segmentation"
    )

    args = parser.parse_args()

    torch.set_num_threads(2)

    # Dataset test tanpa augmentasi.
    dataset = CamVidDataset(
        args.data_root,
        split="test",
        size=(args.height, args.width),
        return_paths=True
    )

    # Memuat model DnCNN.
    dncnn = DnCNN().to(DEVICE).eval()
    load_checkpoint(
        args.dncnn_checkpoint,
        dncnn,
        map_location=DEVICE
    )

    # Memuat model U-Net.
    unet = build_segmentation_model(
        "unet",
        len(dataset.classes)
    ).to(DEVICE).eval()

    load_checkpoint(
        args.unet_checkpoint,
        unet,
        map_location=DEVICE
    )

    # Memuat model DeepLabV3.
    deeplab = build_segmentation_model(
        "deeplabv3",
        len(dataset.classes)
    ).to(DEVICE).eval()

    load_checkpoint(
        args.deeplab_checkpoint,
        deeplab,
        map_location=DEVICE
    )

    output_dir = Path(args.output)
    ensure_dir(output_dir)

    for idx in args.indices:

        if idx < 0 or idx >= len(dataset):
            print(f"Indeks {idx} dilewati: di luar dataset.")
            continue

        clean, target, image_path, mask_path = dataset[idx]

        clean_batch = clean.unsqueeze(0).to(DEVICE)

        # Noise Gaussian dengan seed tetap untuk visualisasi.
        rng = np.random.default_rng(args.seed + idx)

        noise_array = rng.normal(
            loc=0.0,
            scale=args.noise_sigma / 255.0,
            size=clean.shape
        ).astype(np.float32)

        noise = torch.from_numpy(noise_array).unsqueeze(0).to(DEVICE)

        noisy = torch.clamp(clean_batch + noise, 0.0, 1.0)

        # Restorasi menggunakan DnCNN.
        with torch.no_grad():
            restored = dncnn.denoise(noisy)

        # Prediksi U-Net.
        unet_clean = predict_mask(unet, clean_batch)
        unet_restored = predict_mask(unet, restored)

        # Prediksi DeepLabV3.
        deeplab_clean = predict_mask(deeplab, clean_batch)
        deeplab_restored = predict_mask(deeplab, restored)

        # Konversi tensor citra ke format RGB.
        clean_np = clean.permute(1, 2, 0).cpu().numpy()

        noisy_np = (
            noisy[0].permute(1, 2, 0).cpu().numpy()
        )

        restored_np = (
            restored[0].permute(1, 2, 0).cpu().numpy()
        )

        target_np = target.numpy()

        # Menyiapkan delapan panel visualisasi.
        panels = [
            ("Clean Image", clean_np),
            ("Noisy Image", noisy_np),
            ("DnCNN Restored", restored_np),
            (
                "Ground Truth",
                colorize_mask(target_np, dataset.palette)
            ),
            (
                "U-Net - Clean",
                colorize_mask(unet_clean, dataset.palette)
            ),
            (
                "U-Net - Restored",
                colorize_mask(unet_restored, dataset.palette)
            ),
            (
                "DeepLabV3 - Clean",
                colorize_mask(deeplab_clean, dataset.palette)
            ),
            (
                "DeepLabV3 - Restored",
                colorize_mask(deeplab_restored, dataset.palette)
            ),
        ]

        fig, axes = plt.subplots(2, 4, figsize=(16, 8))

        for ax, (title, image) in zip(axes.flat, panels):
            ax.imshow(image)
            ax.set_title(title, fontsize=11)
            ax.axis("off")

        fig.suptitle(
            f"Restoration and Semantic Segmentation Comparison\n"
            f"Image: {Path(image_path).name} | "
            f"Noise Sigma: {args.noise_sigma}",
            fontsize=13
        )

        fig.tight_layout(rect=[0, 0, 1, 0.93])

        filename = f"comparison_{idx:03d}.png"
        save_path = output_dir / filename

        fig.savefig(
            save_path,
            dpi=180,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Visualisasi tersimpan: {save_path}")

    print("\nSeluruh visualisasi selesai.")
    print(f"Folder output: {output_dir}")


if __name__ == "__main__":
    main()
