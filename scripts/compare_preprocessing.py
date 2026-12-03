import argparse
import sys, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TABLE_DIR, FIGURE_DIR
from src.data.camvid import CamVidImageDataset
from src.metrics import psnr, ssim
from src.utils import ensure_dir


def apply_clahe(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    enhanced_l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((enhanced_l, a, b)), cv2.COLOR_LAB2RGB)


def main():
    p = argparse.ArgumentParser(description="Bandingkan preprocessing CLAHE dan Bilateral Filter pada noise sintetis.")
    p.add_argument("--data-root", default="dataset/CamVid")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=352)
    p.add_argument("--output", default=str(TABLE_DIR / "preprocessing_comparison.csv"))
    args = p.parse_args()
    ds = CamVidImageDataset(args.data_root, args.split, (args.height, args.width), crop_size=0)
    rows = []
    fig_dir = ensure_dir(FIGURE_DIR / "preprocessing")
    for idx in tqdm(range(min(len(ds), args.limit)), desc="Perbandingan preprocessing"):
        clean_t = ds[idx]
        clean = (clean_t.permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype(np.uint8)
        for sigma in (15, 25, 50):
            rng = np.random.default_rng(500 + idx * 10 + sigma)
            noisy = np.clip(clean.astype(np.float32) + rng.normal(0, sigma, clean.shape), 0, 255).round().astype(np.uint8)
            methods = {"Noisy": noisy}
            start = time.perf_counter(); methods["CLAHE"] = apply_clahe(noisy); clahe_ms = (time.perf_counter() - start) * 1000
            start = time.perf_counter(); methods["Bilateral"] = cv2.bilateralFilter(noisy, d=7, sigmaColor=50, sigmaSpace=50); bilateral_ms = (time.perf_counter() - start) * 1000
            for name, result in methods.items():
                elapsed = 0.0 if name == "Noisy" else (clahe_ms if name == "CLAHE" else bilateral_ms)
                rows.append({"image_index": idx, "sigma": sigma, "method": name,
                             "PSNR_dB": psnr(clean.astype(np.float32)/255, result.astype(np.float32)/255),
                             "SSIM": ssim(clean.astype(np.float32)/255, result.astype(np.float32)/255),
                             "processing_time_ms": elapsed})
            if idx < 3 and sigma == 25:
                canvas = np.concatenate([clean, noisy, methods["CLAHE"], methods["Bilateral"]], axis=1)
                cv2.imwrite(str(fig_dir / f"preprocessing_{idx:02d}_sigma25.png"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
    output = Path(args.output); ensure_dir(output.parent)
    df = pd.DataFrame(rows); df.to_csv(output, index=False)
    summary = df.groupby(["sigma", "method"], as_index=False).agg(
        PSNR_mean=("PSNR_dB", "mean"), SSIM_mean=("SSIM", "mean"), time_ms_mean=("processing_time_ms", "mean"))
    summary_path = output.with_name(output.stem + "_summary.csv"); summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Hasil: {output}\nRingkasan: {summary_path}")


if __name__ == "__main__":
    main()
