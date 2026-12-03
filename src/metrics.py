import numpy as np
import torch
from skimage.metrics import structural_similarity


def psnr(reference: np.ndarray, estimate: np.ndarray, data_range=1.0):
    reference = np.asarray(reference, dtype=np.float32)
    estimate = np.asarray(estimate, dtype=np.float32)
    mse = float(np.mean((reference - estimate) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * np.log10((data_range ** 2) / mse)


def ssim(reference: np.ndarray, estimate: np.ndarray, data_range=1.0):
    reference = np.asarray(reference, dtype=np.float32)
    estimate = np.asarray(estimate, dtype=np.float32)
    return float(structural_similarity(reference, estimate, channel_axis=-1, data_range=data_range))


def segmentation_metrics(pred: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index=255):
    """Accumulate confusion-derived metrics for a batch; pred/target are HxW or BxHxW."""
    pred = pred.detach().view(-1).to(torch.int64)
    target = target.detach().view(-1).to(torch.int64)
    valid = (target != ignore_index) & (target >= 0) & (target < num_classes)
    pred, target = pred[valid], target[valid]
    if target.numel() == 0:
        return {"pixel_accuracy": float("nan"), "miou": float("nan"), "dice": float("nan"), "confusion": torch.zeros((num_classes, num_classes), dtype=torch.int64)}
    encoded = target * num_classes + pred.clamp(0, num_classes - 1)
    confusion = torch.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = confusion.diag().float()
    gt = confusion.sum(1).float()
    predicted = confusion.sum(0).float()
    union = gt + predicted - tp
    iou = tp / union.clamp_min(1)
    dice = (2 * tp) / (gt + predicted).clamp_min(1)
    present = gt > 0
    miou = iou[present].mean().item() if present.any() else float("nan")
    macro_dice = dice[present].mean().item() if present.any() else float("nan")
    accuracy = (tp.sum() / gt.sum().clamp_min(1)).item()
    return {"pixel_accuracy": accuracy, "miou": miou, "dice": macro_dice, "confusion": confusion}
