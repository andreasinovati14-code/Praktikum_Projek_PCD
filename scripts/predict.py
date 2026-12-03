import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DEVICE, FIGURE_DIR
from src.models.dncnn import DnCNN
from src.models.segmentation import build_segmentation_model, segmentation_logits
from src.utils import load_checkpoint, ensure_dir


def main():
    p = argparse.ArgumentParser(description="Restorasi dan segmentasi satu citra.")
    p.add_argument("--image", required=True)
    p.add_argument("--dncnn-checkpoint", default="outputs/checkpoints/dncnn.pth")
    p.add_argument("--seg-checkpoint", required=True)
    p.add_argument("--model", choices=["unet", "deeplabv3"], default="unet")
    p.add_argument("--num-classes", type=int, default=32)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=352)
    p.add_argument("--output-dir", default=str(FIGURE_DIR / "prediction"))
    args = p.parse_args()
    image = Image.open(args.image).convert("RGB").resize((args.width, args.height), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    dncnn = DnCNN().to(DEVICE).eval(); load_checkpoint(args.dncnn_checkpoint, dncnn, map_location=DEVICE)
    seg = build_segmentation_model(args.model, args.num_classes).to(DEVICE).eval()
    load_checkpoint(args.seg_checkpoint, seg, map_location=DEVICE)
    with torch.no_grad():
        restored = dncnn.denoise(tensor)
        logits = segmentation_logits(seg, restored)
        mask = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    out = ensure_dir(args.output_dir)
    Image.fromarray((restored[0].cpu().permute(1,2,0).numpy().clip(0,1)*255).astype(np.uint8)).save(out / "restored.png")
    Image.fromarray(mask).save(out / "predicted_class_ids.png")
    print(f"Hasil disimpan ke: {out}")


if __name__ == "__main__":
    main()
