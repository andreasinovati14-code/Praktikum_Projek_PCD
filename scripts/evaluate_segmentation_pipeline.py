import argparse
import sys, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DEVICE, TABLE_DIR, IGNORE_INDEX
from src.data.camvid import CamVidDataset
from src.models.dncnn import DnCNN
from src.models.segmentation import build_segmentation_model, segmentation_logits
from src.metrics import segmentation_metrics
from src.utils import load_checkpoint, ensure_dir


def main():
    p = argparse.ArgumentParser(description="Bandingkan segmentasi pada citra bersih, bernoise, dan hasil restorasi.")
    p.add_argument("--data-root", default="dataset/CamVid")
    p.add_argument("--seg-checkpoint", required=True)
    p.add_argument("--model", choices=["unet", "deeplabv3"], required=True)
    p.add_argument("--dncnn-checkpoint", default="outputs/checkpoints/dncnn.pth")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=352)
    p.add_argument("--noise-sigma", type=float, default=25.0)
    p.add_argument("--output", default=None)
    args = p.parse_args()
    ds = CamVidDataset(args.data_root, args.split, (args.height, args.width))
    seg = build_segmentation_model(args.model, len(ds.classes)).to(DEVICE).eval()
    seg_payload = load_checkpoint(args.seg_checkpoint, seg, map_location=DEVICE)
    dncnn = DnCNN().to(DEVICE).eval()
    load_checkpoint(args.dncnn_checkpoint, dncnn, map_location=DEVICE)
    rows = []
    for idx in tqdm(range(min(len(ds), args.limit)), desc="Evaluasi segmentasi"):
        clean, target = ds[idx]
        clean = clean.unsqueeze(0).to(DEVICE)
        target = target.unsqueeze(0)
        noise = torch.randn_like(clean) * (args.noise_sigma / 255.0)
        noisy = torch.clamp(clean + noise, 0, 1)
        with torch.no_grad():
            restored = dncnn.denoise(noisy)
        variants = {"clean": clean, "noisy": noisy, "dncnn_restored": restored}
        for variant, image in variants.items():
            start = time.perf_counter()
            with torch.no_grad():
                logits = segmentation_logits(seg, image)
                pred = logits.argmax(dim=1).cpu()
            if DEVICE.type == "cuda": torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            metrics = segmentation_metrics(pred, target, len(ds.classes), IGNORE_INDEX)
            rows.append({"image_index": idx, "variant": variant, "pixel_accuracy": metrics["pixel_accuracy"],
                         "mIoU": metrics["miou"], "Dice": metrics["dice"], "segmentation_time_ms": elapsed})
    output = Path(args.output or (TABLE_DIR / f"segmentation_pipeline_{args.model}.csv"))
    ensure_dir(output.parent)
    df = pd.DataFrame(rows)
    df.to_csv(output, index=False)
    summary = df.groupby("variant", as_index=False).agg(
        pixel_accuracy_mean=("pixel_accuracy", "mean"), mIoU_mean=("mIoU", "mean"),
        Dice_mean=("Dice", "mean"), time_ms_mean=("segmentation_time_ms", "mean"))
    summary.to_csv(output.with_name(output.stem + "_summary.csv"), index=False)
    print(summary.to_string(index=False))
    print(f"Hasil tersimpan: {output}")


if __name__ == "__main__":
    main()
