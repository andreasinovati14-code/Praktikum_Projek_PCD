from pathlib import Path
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_checkpoint(path, model, optimizer=None, epoch=None, extra=None):
    path = Path(path)
    ensure_dir(path.parent)
    payload = {"model_state": model.state_dict(), "epoch": epoch, "extra": extra or {}}
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(path, model, map_location="cpu", strict=True):
    payload = torch.load(path, map_location=map_location)
    state = payload.get("model_state", payload)
    model.load_state_dict(state, strict=strict)
    return payload
