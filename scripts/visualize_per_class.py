
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

INPUT = Path("outputs/tables/final/per_class_metrics.csv")
OUTPUT = Path("outputs/figures/segmentation/per_class")

OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Abaikan kelas yang tidak memiliki ground truth.
df = df.dropna(subset=["IoU"])

models = ["unet", "deeplabv3"]
variants = ["clean", "noisy", "dncnn_restored"]

for model in models:
    for variant in variants:
        subset = df[
            (df["model"] == model)
            & (df["variant"] == variant)
        ].copy()

        subset = subset.sort_values("IoU", ascending=True)

        fig, ax = plt.subplots(figsize=(12, 10))

        ax.barh(
            subset["class_name"],
            subset["IoU"]
        )

        ax.set_xlim(0, 1)
        ax.set_xlabel("Intersection over Union (IoU)")
        ax.set_ylabel("Class")
        ax.set_title(
            f"{model.upper()} - {variant.replace('_', ' ').title()}"
        )

        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()

        filename = f"iou_{model}_{variant}.png"

        fig.savefig(
            OUTPUT / filename,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

print("Semua grafik IoU per kelas berhasil dibuat.")
print("Lokasi:", OUTPUT)
