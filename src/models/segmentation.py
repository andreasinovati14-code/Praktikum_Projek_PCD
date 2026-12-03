import torch
from torch import nn
from .unet import UNet


def build_segmentation_model(name: str, num_classes: int, pretrained_backbone: bool = False):
    name = name.lower()
    if name == "unet":
        return UNet(num_classes=num_classes)
    if name == "deeplabv3":
        try:
            from torchvision.models import MobileNet_V3_Large_Weights
            from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large
        except Exception as exc:
            raise RuntimeError("TorchVision segmentation model tidak dapat diimpor. Periksa kecocokan versi torch dan torchvision.") from exc
        backbone_weights = MobileNet_V3_Large_Weights.DEFAULT if pretrained_backbone else None
        return deeplabv3_mobilenet_v3_large(
            weights=None,
            weights_backbone=backbone_weights,
            num_classes=num_classes,
            aux_loss=False,
        )
    raise ValueError("Model harus 'unet' atau 'deeplabv3'.")


def segmentation_logits(model, images):
    output = model(images)
    if isinstance(output, dict):
        return output["out"]
    return output
