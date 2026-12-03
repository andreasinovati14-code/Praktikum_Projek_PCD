import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.camvid import CamVidDataset


def main():
    parser = argparse.ArgumentParser(description="Periksa pasangan citra dan mask CamVid.")
    parser.add_argument("--data-root", default="dataset/CamVid")
    args = parser.parse_args()
    root = Path(args.data_root)
    ok = True
    for split in ("train", "val", "test"):
        try:
            ds = CamVidDataset(root, split=split)
            print(f"[OK] {split}: {len(ds)} pasangan; {len(ds.classes)} kelas")
            if split == "train":
                print("Kelas:", ", ".join(f"{i}:{name}" for i, name in enumerate(ds.classes)))
        except Exception as exc:
            ok = False
            print(f"[GAGAL] {split}: {exc}")
    if not ok:
        raise SystemExit("Dataset belum siap. Periksa struktur folder, class_dict.csv, dan nama mask.")
    print("Pemeriksaan dataset selesai.")


if __name__ == "__main__":
    main()
