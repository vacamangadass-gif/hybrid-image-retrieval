"""Deep CNN feature extraction, PCA reduction, and gallery-only ResNet fine-tuning."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible training and evaluation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve requested compute device ('auto', 'cuda', 'cpu', etc.)."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def l2_normalize(features: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize 1D or 2D feature arrays into float32."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / max(norm, eps)).astype(np.float32, copy=False)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (arr / norms).astype(np.float32, copy=False)


def _normalize_image_array(img: np.ndarray | Image.Image) -> np.ndarray:
    """Ensure a single image is an (H, W, 3) uint8 RGB NumPy array."""
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {arr.shape}")
    return arr


def build_resnet_classifier(
    model_name: str = "resnet50",
    num_classes: int = 10,
    pretrained: bool = True,
) -> tuple[nn.Module, str]:
    """Build a ResNet classifier with a custom ``num_classes`` head."""
    key = model_name.lower()
    if key == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        weights_desc = "IMAGENET1K_V1" if pretrained else "none"
    elif key in {"resnet50", "resnet50_ft"}:
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        weights_desc = "IMAGENET1K_V2" if pretrained else "none"
    else:
        raise ValueError(
            f"Unsupported model_name={model_name!r}; expected 'resnet18', 'resnet50', or 'resnet50_ft'."
        )

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model, weights_desc


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for candidate_key in ("model_state_dict", "state_dict"):
            if candidate_key in checkpoint and isinstance(
                checkpoint[candidate_key], dict
            ):
                return checkpoint[candidate_key]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise ValueError("Unsupported checkpoint format; expected state_dict or dict.")


class DeepFeatureExtractor:
    """CNN global average pooling feature extractor with L2 normalization and optional PCA."""

    def __init__(
        self,
        model_name: str = "resnet50",
        weights_path: str | Path | None = None,
        pca_path: str | Path | None = None,
        device: str = "auto",
        image_size: int = 224,
        use_amp: bool = True,
    ) -> None:
        self.model_name = model_name
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.pca_path = Path(pca_path) if pca_path is not None else None
        self.device = resolve_device(device)
        self.image_size = int(image_size)
        self.use_amp = bool(use_amp and self.device.type == "cuda")

        self.model, self.backbone_dim, self.weights_desc = self._load_backbone()
        self.model.to(self.device)
        self.model.eval()

        self.pca: PCA | None = None
        if self.pca_path is not None:
            self.pca = joblib.load(self.pca_path)

        self._mean = torch.tensor(
            IMAGENET_MEAN, dtype=torch.float32, device=self.device
        ).view(1, 3, 1, 1)
        self._std = torch.tensor(
            IMAGENET_STD, dtype=torch.float32, device=self.device
        ).view(1, 3, 1, 1)

    @property
    def output_dim(self) -> int:
        if self.pca is not None:
            return int(self.pca.n_components_)
        return self.backbone_dim

    def _load_backbone(self) -> tuple[nn.Module, int, str]:
        key = self.model_name.lower()
        use_imagenet = self.weights_path is None

        if key == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if use_imagenet else None
            model = models.resnet18(weights=weights)
            weights_desc = "IMAGENET1K_V1" if use_imagenet else str(self.weights_path)
        elif key in {"resnet50", "resnet50_ft"}:
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if use_imagenet else None
            model = models.resnet50(weights=weights)
            weights_desc = "IMAGENET1K_V2" if use_imagenet else str(self.weights_path)
        else:
            raise ValueError(
                f"Unsupported model_name={self.model_name!r}; expected 'resnet18', 'resnet50', or 'resnet50_ft'."
            )

        backbone_dim = int(model.fc.in_features)
        model.fc = nn.Identity()

        if self.weights_path is not None:
            checkpoint = torch.load(
                self.weights_path, map_location="cpu", weights_only=True
            )
            state_dict = _extract_state_dict(checkpoint)
            backbone_state = {
                k.removeprefix("module."): v
                for k, v in state_dict.items()
                if not k.removeprefix("module.").startswith("fc.")
            }
            missing, unexpected = model.load_state_dict(backbone_state, strict=False)
            if missing:
                raise RuntimeError(
                    f"Missing backbone keys when loading {self.weights_path}: {missing}"
                )
            if unexpected:
                raise RuntimeError(
                    f"Unexpected keys when loading {self.weights_path}: {unexpected}"
                )

        return model, backbone_dim, weights_desc

    def _preprocess_tensor(self, batch_uint8: np.ndarray) -> torch.Tensor:
        """Convert (B, H, W, 3) uint8 RGB array into normalized (B, 3, 224, 224) tensor on device."""
        tensor = torch.from_numpy(np.ascontiguousarray(batch_uint8))
        tensor = tensor.to(self.device, non_blocking=self.device.type == "cuda")
        tensor = tensor.permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
        if tensor.shape[2] != self.image_size or tensor.shape[3] != self.image_size:
            tensor = F.interpolate(
                tensor,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        tensor = (tensor - self._mean) / self._std
        return tensor

    def _forward_batch_np(self, batch_uint8: np.ndarray) -> np.ndarray:
        x = self._preprocess_tensor(batch_uint8)
        amp_dtype = (
            torch.bfloat16
            if (self.use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        with torch.inference_mode():
            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    feats = self.model(x)
            else:
                feats = self.model(x)
        return feats.float().cpu().numpy()

    def extract_batch(
        self,
        images_uint8_rgb: np.ndarray | Sequence[np.ndarray | Image.Image],
        batch_size: int = 128,
    ) -> np.ndarray:
        """Extract L2-normalized (and optional PCA + re-L2) features for a batch of RGB images."""
        if isinstance(images_uint8_rgb, np.ndarray):
            if images_uint8_rgb.ndim == 3:
                arr = images_uint8_rgb[None, ...]
            elif images_uint8_rgb.ndim == 4:
                arr = images_uint8_rgb
            else:
                raise ValueError(
                    f"Expected 3D or 4D array, got shape {images_uint8_rgb.shape}"
                )
            n_samples = len(arr)
            if n_samples == 0:
                return np.empty((0, self.output_dim), dtype=np.float32)

            chunks: list[np.ndarray] = []
            for start in range(0, n_samples, batch_size):
                batch = arr[start : start + batch_size]
                if batch.dtype != np.uint8:
                    batch = np.stack([_normalize_image_array(im) for im in batch])
                chunks.append(self._forward_batch_np(batch))
            raw_features = np.concatenate(chunks, axis=0)
        else:
            img_list = [_normalize_image_array(im) for im in images_uint8_rgb]
            n_samples = len(img_list)
            if n_samples == 0:
                return np.empty((0, self.output_dim), dtype=np.float32)

            shapes = {im.shape for im in img_list}
            if len(shapes) == 1:
                stacked = np.stack(img_list, axis=0)
                return self.extract_batch(stacked, batch_size=batch_size)

            # Varying image dimensions: resize per image to image_size before batching
            resized = np.stack(
                [
                    np.asarray(
                        Image.fromarray(im).resize(
                            (self.image_size, self.image_size), Image.Resampling.BILINEAR
                        ),
                        dtype=np.uint8,
                    )
                    for im in img_list
                ],
                axis=0,
            )
            return self.extract_batch(resized, batch_size=batch_size)

        features = l2_normalize(raw_features)
        if self.pca is not None:
            projected = self.pca.transform(features).astype(np.float32, copy=False)
            features = l2_normalize(projected)
        return features.astype(np.float32, copy=False)

    def extract_single(self, img_rgb_uint8: np.ndarray | Image.Image) -> np.ndarray:
        """Extract a single 1D float32 L2-normalized feature vector."""
        img = _normalize_image_array(img_rgb_uint8)
        feat = self.extract_batch(img[None, ...], batch_size=1)
        return feat[0]


def fit_and_apply_pca(
    gallery_features: np.ndarray,
    query_features: np.ndarray,
    n_components: int,
    pca_save_path: str | Path | None = None,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, PCA, float, float]:
    """Fit PCA STRICTLY on ``gallery_features``, transform gallery & query, and re-L2-normalize."""
    gallery_f32 = np.asarray(gallery_features, dtype=np.float32)
    query_f32 = np.asarray(query_features, dtype=np.float32)

    t0 = time.perf_counter()
    pca = PCA(
        n_components=n_components,
        svd_solver="randomized",
        random_state=random_state,
    )
    gallery_pca = l2_normalize(pca.fit_transform(gallery_f32))
    gallery_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    query_pca = l2_normalize(pca.transform(query_f32))
    query_time = time.perf_counter() - t1

    if pca_save_path is not None:
        save_p = Path(pca_save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pca, save_p)

    return gallery_pca, query_pca, pca, gallery_time, query_time


class _InMemoryImageDataset(Dataset):
    """Lightweight dataset wrapping uint8 RGB NumPy arrays for torchvision transforms."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        transform: transforms.Compose,
    ) -> None:
        self.images = images
        self.labels = labels.astype(np.int64, copy=False)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        pil_img = Image.fromarray(self.images[idx], mode="RGB")
        return self.transform(pil_img), int(self.labels[idx])


def finetune_resnet(
    gallery_images: np.ndarray,
    gallery_labels: np.ndarray,
    weights_save_path: str | Path,
    history_save_path: str | Path,
    backbone: str = "resnet50",
    num_classes: int = 10,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    val_ratio: float = 0.1,
    label_smoothing: float = 0.1,
    image_size: int = 224,
    num_workers: int = 4,
    device: str = "auto",
    use_amp: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune pretrained ResNet STRICTLY on gallery_images / gallery_labels (90/10 internal split).

    Query images are NEVER passed to or accessed by this function, guaranteeing zero data leakage.
    """
    set_seed(seed)
    dev = resolve_device(device)
    amp_enabled = bool(use_amp and dev.type == "cuda")
    use_bf16 = bool(amp_enabled and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=seed
    )
    train_idx, val_idx = next(splitter.split(gallery_images, gallery_labels))

    train_tf = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(image_size, padding=20, padding_mode="reflect"),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    train_ds = _InMemoryImageDataset(
        gallery_images[train_idx], gallery_labels[train_idx], transform=train_tf
    )
    val_ds = _InMemoryImageDataset(
        gallery_images[val_idx], gallery_labels[val_idx], transform=val_tf
    )

    pin_memory = dev.type == "cuda"
    effective_workers = num_workers if dev.type == "cuda" else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=effective_workers,
        pin_memory=pin_memory,
        persistent_workers=effective_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=effective_workers,
        pin_memory=pin_memory,
        persistent_workers=effective_workers > 0,
    )

    model, weights_desc = build_resnet_classifier(
        model_name=backbone, num_classes=num_classes, pretrained=True
    )
    model.to(dev)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled and not use_bf16)

    weights_p = Path(weights_save_path)
    weights_p.parent.mkdir(parents=True, exist_ok=True)
    history_p = Path(history_save_path)
    history_p.parent.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    best_epoch = 0
    epoch_records: list[dict[str, Any]] = []
    t_total_start = time.perf_counter()

    device_name = (
        torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev)
    )
    print(
        f"[finetune_resnet] Starting {backbone} ({weights_desc}) on {device_name} | "
        f"train={len(train_ds)}, gallery_val={len(val_ds)}, epochs={epochs}, "
        f"amp={amp_enabled} ({'bf16' if use_bf16 else 'fp16' if amp_enabled else 'fp32'})"
    )

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(dev, non_blocking=pin_memory)
            y_batch = y_batch.to(dev, non_blocking=pin_memory)

            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(x_batch)
                    loss = criterion(logits, y_batch)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            else:
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()

            bs = y_batch.size(0)
            running_loss += float(loss.item()) * bs
            correct += int((logits.argmax(dim=1) == y_batch).sum().item())
            total += bs

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.inference_mode():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(dev, non_blocking=pin_memory)
                y_batch = y_batch.to(dev, non_blocking=pin_memory)
                if amp_enabled:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits = model(x_batch)
                        loss = criterion(logits, y_batch)
                else:
                    logits = model(x_batch)
                    loss = criterion(logits, y_batch)
                bs = y_batch.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_correct += int((logits.argmax(dim=1) == y_batch).sum().item())
                val_total += bs

        val_loss = val_loss_sum / max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)
        ep_time = time.perf_counter() - t_ep

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "lr": current_lr,
            "epoch_time_sec": round(ep_time, 3),
        }
        epoch_records.append(record)

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "backbone": backbone,
                    "num_classes": num_classes,
                    "best_epoch": best_epoch,
                    "best_val_acc": best_val_acc,
                    "train_size": len(train_ds),
                    "val_size": len(val_ds),
                    "seed": seed,
                    "split_policy": "gallery_only_90_10_stratified",
                    "model_state_dict": {
                        k: v.detach().cpu() for k, v in model.state_dict().items()
                    },
                },
                weights_p,
            )
            marker = " *best*"

        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={current_lr:.2e} | {ep_time:.1f}s{marker}",
            flush=True,
        )

    total_time = time.perf_counter() - t_total_start
    summary: dict[str, Any] = {
        "backbone": backbone,
        "pretrained_weights": weights_desc,
        "num_classes": num_classes,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "val_ratio": val_ratio,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "split_policy": "gallery_only_90_10_stratified",
        "seed": seed,
        "device": device_name,
        "amp": amp_enabled,
        "amp_dtype": "bfloat16" if use_bf16 else ("float16" if amp_enabled else "float32"),
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 6),
        "final_train_acc": epoch_records[-1]["train_acc"],
        "final_val_acc": epoch_records[-1]["val_acc"],
        "total_time_sec": round(total_time, 3),
        "history": epoch_records,
        "train_loss": [r["train_loss"] for r in epoch_records],
        "train_acc": [r["train_acc"] for r in epoch_records],
        "val_loss": [r["val_loss"] for r in epoch_records],
        "val_acc": [r["val_acc"] for r in epoch_records],
        "lr_schedule": [r["lr"] for r in epoch_records],
    }

    with history_p.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
