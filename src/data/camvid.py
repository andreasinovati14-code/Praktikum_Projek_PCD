from pathlib import Path
import csv
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _find_dirs(root: Path, split: str):
    candidates = [
        (root / "images" / split, root / "masks" / split),
        (root / split, root / f"{split}_labels"),
    ]
    for image_dir, mask_dir in candidates:
        if image_dir.is_dir() and mask_dir.is_dir():
            return image_dir, mask_dir
    raise FileNotFoundError(
        f"Folder split '{split}' tidak ditemukan. Gunakan images/{split} + masks/{split} "
        f"atau {split} + {split}_labels di dalam {root}."
    )


def load_class_dict(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"class_dict.csv tidak ditemukan: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("class_dict.csv kosong atau header tidak terbaca.")
    first = {k.strip().lower(): k for k in rows[0].keys() if k}
    def choose(*names):
        for name in names:
            if name in first:
                return first[name]
        raise ValueError(f"Kolom {names} tidak ditemukan di class_dict.csv. Kolom tersedia: {list(first)}")
    name_col = choose("name", "class", "class_name")
    r_col = choose("r", "red")
    g_col = choose("g", "green")
    b_col = choose("b", "blue")
    classes, palette = [], []
    for row in rows:
        try:
            classes.append(str(row[name_col]).strip())
            palette.append((int(float(row[r_col])), int(float(row[g_col])), int(float(row[b_col]))))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Baris class_dict.csv tidak valid: {row}") from exc
    if len(set(palette)) != len(palette):
        raise ValueError("Terdapat warna RGB duplikat pada class_dict.csv.")
    return classes, palette


def find_mask(mask_dir: Path, image_path: Path):
    candidates = [
        mask_dir / image_path.name,
        mask_dir / f"{image_path.stem}_L.png",
        mask_dir / f"{image_path.stem}.png",
        mask_dir / f"{image_path.stem}_L.jpg",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    # Handle image with suffix differences such as _L.
    matches = list(mask_dir.glob(f"{image_path.stem}*"))
    matches = [p for p in matches if p.suffix.lower() in IMAGE_EXTS]
    return matches[0] if len(matches) == 1 else None


def color_mask_to_ids(mask_rgb: np.ndarray, palette):
    """Convert RGB color mask to class IDs; unknown colors become IGNORE_INDEX."""
    h, w, _ = mask_rgb.shape
    label = np.full((h, w), 255, dtype=np.uint8)
    for class_id, color in enumerate(palette):
        color_arr = np.asarray(color, dtype=np.uint8)
        label[np.all(mask_rgb == color_arr, axis=-1)] = class_id
    return label


class CamVidDataset(Dataset):
    def __init__(self, root, split="train", size=(256, 352), return_paths=False):
        self.root = Path(root)
        self.split = split
        self.height, self.width = int(size[0]), int(size[1])
        self.return_paths = return_paths
        self.augment = (split == "train")
        self.image_dir, self.mask_dir = _find_dirs(self.root, split)
        self.classes, self.palette = load_class_dict(self.root / "class_dict.csv")
        self.samples = []
        for image_path in sorted(self.image_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                mask_path = find_mask(self.mask_dir, image_path)
                if mask_path is not None:
                    self.samples.append((image_path, mask_path))
        if not self.samples:
            raise RuntimeError(f"Tidak ada pasangan gambar-mask yang ditemukan pada split '{split}'.")

    def __len__(self):
        return len(self.samples)

    def _read_mask(self, path):
        mask = np.asarray(Image.open(path))
        if mask.ndim == 2:
            # Support indexed masks where values already are class IDs.
            ids = mask.astype(np.uint8)
            ids[ids >= len(self.classes)] = 255
            return ids
        if mask.ndim == 3:
            return color_mask_to_ids(mask[..., :3], self.palette)
        raise ValueError(f"Format mask tidak didukung: {path}")

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        image = Image.open(image_path).convert("RGB").resize((self.width, self.height), Image.Resampling.BILINEAR)
        mask = Image.fromarray(self._read_mask(mask_path)).resize((self.width, self.height), Image.Resampling.NEAREST)
        image_np = np.asarray(image, dtype=np.float32) / 255.0
        mask_np = np.asarray(mask, dtype=np.uint8)
        if self.augment and np.random.random() < 0.5:
            image_np = np.ascontiguousarray(image_np[:, ::-1, :])
            mask_np = np.ascontiguousarray(mask_np[:, ::-1])
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()
        mask_tensor = torch.from_numpy(mask_np.astype(np.int64)).contiguous()
        if self.return_paths:
            return image_tensor, mask_tensor, str(image_path), str(mask_path)
        return image_tensor, mask_tensor


class CamVidImageDataset(Dataset):
    """Image-only dataset for self-supervised synthetic-noise restoration training."""
    def __init__(self, root, split="train", size=(256, 352), crop_size=128):
        self.root = Path(root)
        self.image_dir, _ = _find_dirs(self.root, split)
        self.paths = sorted(p for p in self.image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not self.paths:
            raise RuntimeError(f"Tidak ada gambar pada {self.image_dir}")
        self.height, self.width = int(size[0]), int(size[1])
        self.crop_size = int(crop_size)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        img = Image.open(self.paths[index]).convert("RGB").resize((self.width, self.height), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        if self.crop_size > 0:
            _, h, w = tensor.shape
            ch = min(self.crop_size, h)
            cw = min(self.crop_size, w)
            top = np.random.randint(0, h - ch + 1) if h > ch else 0
            left = np.random.randint(0, w - cw + 1) if w > cw else 0
            tensor = tensor[:, top:top + ch, left:left + cw]
        return tensor
