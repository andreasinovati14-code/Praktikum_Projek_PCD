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
from src.config import DEVICE, TABLE_DIR, FIGURE_DIR
from src.data.camvid import CamVidImageDataset
from src.models.dncnn import DnCNN
from src.metrics import psnr, ssim
from src.utils import load_checkpoint, ensure_dir


def to_hwc(t):
    return t.detach().cpu().permute(1, 2, 0).numpy().clip(0, 1)


def main():
    p = argparse.ArgumentParser(description="Evaluasi kualitas restorasi pada noise sintetis.")
    p.add_argument("--data-root", default="dataset/CamVid")
    p.add_argument("--checkpoint", default="outputs/checkpoints/dncnn.pth")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=352)
    p.add_argument("--output", default=str(TABLE_DIR / "restoration_metrics.csv"))
    args = p.parse_args()
    ds = CamVidImageDataset(args.data_root, args.split, (args.height, args.width), crop_size=0)
    model = DnCNN().to(DEVICE).eval()
    load_checkpoint(args.checkpoint, model, map_location=DEVICE)
    rows = []
    fig_dir = ensure_dir(FIGURE_DIR / "restoration")
    for idx in tqdm(range(min(len(ds), args.limit)), desc="Evaluasi restorasi"):
        clean_t = ds[idx].unsqueeze(0).to(DEVICE)
        clean = to_hwc(clean_t[0])
        for sigma in (15, 25, 50):
            rng = np.random.default_rng(1000 + idx * 10 + sigma)
            noisy = np.clip(clean + rng.normal(0, sigma / 255.0, clean.shape), 0, 1).astype(np.float32)
            noisy_u8 = (noisy * 255).round().astype(np.uint8)
            bilateral = cv2.bilateralFilter(noisy_u8, d=7, sigmaColor=50, sigmaSpace=50).astype(np.float32) / 255.0
            median = cv2.medianBlur(noisy_u8, 3).astype(np.float32) / 255.0
            noisy_t = torch.from_numpy(noisy).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.no_grad():
                restored = model.denoise(noisy_t)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            restored_np = to_hwc(restored[0])
            for name, estimate, duration in [
                ("Noisy", noisy, 0.0), ("Bilateral", bilateral, float("nan")),
                ("Median", median, float("nan")), ("DnCNN", restored_np, elapsed)
            ]:
                rows.append({"image_index": idx, "sigma": sigma, "method": name,
                             "PSNR_dB": psnr(clean, estimate), "SSIM": ssim(clean, estimate),
                             "inference_time_ms": duration})
            if idx < 3 and sigma == 25:
                canvas = np.concatenate([clean, noisy, bilateral, restored_np], axis=1)
                cv2.imwrite(str(fig_dir / f"sample_{idx:02d}_sigma25.png"), cv2.cvtColor((canvas * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR))
    output = Path(args.output); ensure_dir(output.parent)
    pd.DataFrame(rows).to_csv(output, index=False)
    summary = pd.DataFrame(rows).groupby(["sigma", "method"], as_index=False).agg(
        PSNR_mean=("PSNR_dB", "mean"), PSNR_std=("PSNR_dB", "std"),
        SSIM_mean=("SSIM", "mean"), SSIM_std=("SSIM", "std"), time_ms_mean=("inference_time_ms", "mean"))
    summary_path = output.with_name(output.stem + "_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Detail: {output}\nRingkasan: {summary_path}")


if __name__ == "__main__":
    main()
