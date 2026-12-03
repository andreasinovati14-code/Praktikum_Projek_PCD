import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import TABLE_DIR
from src.data.camvid import CamVidDataset
from src.features import extract_glcm_features, extract_hu_moments
from src.utils import ensure_dir


def main():
    p = argparse.ArgumentParser(description="Ekstraksi fitur GLCM dan Hu Moments dari CamVid.")
    p.add_argument("--data-root", default="dataset/CamVid")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--target-class", type=int, default=1, help="Indeks kelas untuk Hu Moments (lihat class_dict.csv).")
    p.add_argument("--output", default=str(TABLE_DIR / "features_glcm_hu.csv"))
    args = p.parse_args()
    ds = CamVidDataset(args.data_root, args.split, (256, 352), return_paths=True)
    if args.target_class < 0 or args.target_class >= len(ds.classes):
        raise ValueError(f"target-class harus antara 0 sampai {len(ds.classes)-1}")
    rows = []
    for i in range(min(len(ds), args.limit)):
        image_t, mask_t, image_path, _ = ds[i]
        rgb = np.asarray(Image.open(image_path).convert("RGB").resize((ds.width, ds.height)))
        binary = (mask_t.numpy() == args.target_class).astype(np.uint8)
        row = {"image": Path(image_path).name, "target_class_id": args.target_class,
               "target_class_name": ds.classes[args.target_class]}
        row.update(extract_glcm_features(rgb))
        row.update(extract_hu_moments(binary))
        rows.append(row)
    output = Path(args.output); ensure_dir(output.parent)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Fitur GLCM dan Hu Moments tersimpan: {output}")


if __name__ == "__main__":
    main()
