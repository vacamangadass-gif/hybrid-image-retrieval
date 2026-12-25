"""Image preprocessing, color space conversion, and augmentation utilities."""

from __future__ import annotations

from typing import Final

import cv2
import numpy as np

PERTURBATION_KINDS: Final[tuple[str, ...]] = (
    "gaussian_noise",
    "gaussian_blur",
    "rotation_15",
    "contrast_shift",
)


def ensure_uint8_rgb(img: np.ndarray) -> np.ndarray:
    """Validate and convert an image array into contiguous uint8 RGB (H, W, 3)."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"Expected image with shape (H, W, 3), (H, W, 4), or (H, W); got {arr.shape}"
        )

    if arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        if not np.all(np.isfinite(arr_f)):
            raise ValueError("Image array contains NaN or infinite values.")
        if arr_f.size > 0 and arr_f.max() <= 1.0 and arr_f.min() >= 0.0:
            arr_f = arr_f * 255.0
        arr = np.clip(np.rint(arr_f), 0, 255).astype(np.uint8)

    return np.ascontiguousarray(arr)


def resize_image(
    img: np.ndarray,
    size: int | tuple[int, int] = 128,
    interpolation: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    """Resize an image to ``size`` using OpenCV (default ``INTER_CUBIC``).

    Supports square sizes (e.g., 32, 64, 128, 224) or explicit ``(height, width)``.
    """
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = ensure_uint8_rgb(arr)
    elif arr.ndim == 2:
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(arr)
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    if isinstance(size, int):
        if size <= 0:
            raise ValueError(f"Target size must be positive, got {size}")
        target_h, target_w = size, size
    else:
        target_h, target_w = int(size[0]), int(size[1])
        if target_h <= 0 or target_w <= 0:
            raise ValueError(f"Target size must be positive, got {size}")

    h, w = arr.shape[:2]
    if h == target_h and w == target_w:
        return arr.copy()

    resized = cv2.resize(arr, (target_w, target_h), interpolation=interpolation)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def rgb_to_hsv(img_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to OpenCV HSV (H in [0, 179], S/V in [0, 255])."""
    rgb = ensure_uint8_rgb(img_rgb)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def hsv_to_rgb(img_hsv: np.ndarray) -> np.ndarray:
    """Convert OpenCV uint8 HSV image back to uint8 RGB."""
    hsv = ensure_uint8_rgb(img_hsv)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def rgb_to_gray(img_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB (or already grayscale) image to 2D uint8 grayscale."""
    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(arr)
    rgb = ensure_uint8_rgb(arr)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def rotate_image(
    img_rgb: np.ndarray,
    angle: float = 15.0,
    border_mode: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    """Rotate an RGB image around its center by ``angle`` degrees (counter-clockwise)."""
    rgb = ensure_uint8_rgb(img_rgb)
    h, w = rgb.shape[:2]
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)
    rotated = cv2.warpAffine(
        rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
    )
    return np.ascontiguousarray(rotated, dtype=np.uint8)


def horizontal_flip(img_rgb: np.ndarray) -> np.ndarray:
    """Flip an RGB image horizontally (left-right mirror)."""
    rgb = ensure_uint8_rgb(img_rgb)
    return np.ascontiguousarray(cv2.flip(rgb, 1), dtype=np.uint8)


def scale_image(
    img_rgb: np.ndarray,
    scale: float = 1.2,
    border_mode: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    """Scale (zoom in/out) an RGB image around its center while preserving shape."""
    if scale <= 0:
        raise ValueError(f"Scale factor must be positive, got {scale}")
    rgb = ensure_uint8_rgb(img_rgb)
    h, w = rgb.shape[:2]
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, 0.0, float(scale))
    scaled = cv2.warpAffine(
        rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
    )
    return np.ascontiguousarray(scaled, dtype=np.uint8)


def affine_augment(
    img_rgb: np.ndarray,
    angle: float = 0.0,
    scale: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
    flip_h: bool = False,
    border_mode: int = cv2.BORDER_REFLECT_101,
) -> np.ndarray:
    """Apply combined affine rotation, scale, translation, and optional horizontal flip."""
    if scale <= 0:
        raise ValueError(f"Scale factor must be positive, got {scale}")
    rgb = ensure_uint8_rgb(img_rgb)
    if flip_h:
        rgb = cv2.flip(rgb, 1)
    h, w = rgb.shape[:2]
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(angle), float(scale))
    matrix[0, 2] += float(tx)
    matrix[1, 2] += float(ty)
    warped = cv2.warpAffine(
        rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=border_mode,
    )
    return np.ascontiguousarray(warped, dtype=np.uint8)


def add_gaussian_noise(
    img_rgb: np.ndarray,
    sigma: float = 15.0,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add zero-mean Gaussian pixel noise (std ``sigma`` on [0, 255] scale)."""
    if sigma < 0:
        raise ValueError(f"Noise sigma must be non-negative, got {sigma}")
    rgb = ensure_uint8_rgb(img_rgb)
    if sigma == 0:
        return rgb.copy()
    generator = rng if rng is not None else np.random.default_rng(seed)
    noise = generator.normal(loc=0.0, scale=float(sigma), size=rgb.shape)
    noisy = np.clip(rgb.astype(np.float32) + noise, 0.0, 255.0)
    return np.ascontiguousarray(np.rint(noisy), dtype=np.uint8)


def gaussian_blur(
    img_rgb: np.ndarray,
    ksize: int = 3,
    sigma: float = 1.0,
) -> np.ndarray:
    """Apply Gaussian blur smoothing to an RGB image."""
    rgb = ensure_uint8_rgb(img_rgb)
    k = max(3, int(ksize))
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(rgb, (k, k), sigmaX=float(sigma), sigmaY=float(sigma))
    return np.ascontiguousarray(blurred, dtype=np.uint8)


def contrast_stretch(
    img_rgb: np.ndarray,
    low_pct: float = 2.0,
    high_pct: float = 98.0,
    method: str = "percentile",
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (4, 4),
) -> np.ndarray:
    """Enhance image contrast via percentile linear stretching or LAB-space CLAHE."""
    rgb = ensure_uint8_rgb(img_rgb)
    mode = method.lower()

    if mode == "percentile":
        if not (0.0 <= low_pct < high_pct <= 100.0):
            raise ValueError(
                f"Expected 0 <= low_pct < high_pct <= 100, got ({low_pct}, {high_pct})"
            )
        out = np.empty_like(rgb, dtype=np.uint8)
        for ch in range(3):
            channel = rgb[:, :, ch].astype(np.float32)
            p_low, p_high = np.percentile(channel, (low_pct, high_pct))
            if p_high - p_low < 1e-5:
                out[:, :, ch] = rgb[:, :, ch]
            else:
                stretched = (channel - p_low) * (255.0 / (p_high - p_low))
                out[:, :, ch] = np.clip(np.rint(stretched), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(out, dtype=np.uint8)

    if mode == "clahe":
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=float(clip_limit),
            tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
        )
        l_eq = clahe.apply(l_ch)
        merged = cv2.merge((l_eq, a_ch, b_ch))
        return np.ascontiguousarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB), dtype=np.uint8)

    raise ValueError(
        f"Unsupported contrast_stretch method {method!r}; choose 'percentile' or 'clahe'."
    )


def adjust_contrast_brightness(
    img_rgb: np.ndarray,
    alpha: float = 1.35,
    beta: float = 25.0,
) -> np.ndarray:
    """Shift contrast (``alpha`` around mid-gray 128) and brightness (``beta``)."""
    rgb = ensure_uint8_rgb(img_rgb).astype(np.float32)
    shifted = float(alpha) * (rgb - 128.0) + 128.0 + float(beta)
    return np.ascontiguousarray(np.clip(np.rint(shifted), 0.0, 255.0), dtype=np.uint8)


def apply_perturbation(
    img_rgb: np.ndarray,
    kind: str,
    seed: int = 42,
) -> np.ndarray:
    """Apply a deterministic perturbation for robustness experiments.

    Supported ``kind`` values:
    - ``"gaussian_noise"``: additive Gaussian noise (sigma=15.0, deterministic via ``seed``)
    - ``"gaussian_blur"``: Gaussian blur (ksize=3, sigma=1.0 for <96px; ksize=5, sigma=1.5 for >=96px)
    - ``"rotation_15"``: 15-degree counter-clockwise affine rotation
    - ``"contrast_shift"``: contrast & brightness shift (alpha=1.35, beta=+25.0)
    - ``"clean"`` / ``"none"``: returns an unmodified copy
    """
    rgb = ensure_uint8_rgb(img_rgb)
    norm_kind = kind.strip().lower()

    if norm_kind in {"clean", "none"}:
        return rgb.copy()
    if norm_kind == "gaussian_noise":
        return add_gaussian_noise(rgb, sigma=15.0, seed=seed)
    if norm_kind == "gaussian_blur":
        min_side = min(rgb.shape[0], rgb.shape[1])
        if min_side >= 96:
            return gaussian_blur(rgb, ksize=5, sigma=1.5)
        return gaussian_blur(rgb, ksize=3, sigma=1.0)
    if norm_kind == "rotation_15":
        return rotate_image(rgb, angle=15.0)
    if norm_kind == "contrast_shift":
        return adjust_contrast_brightness(rgb, alpha=1.35, beta=25.0)

    raise ValueError(
        f"Unsupported perturbation kind {kind!r}. Expected one of {PERTURBATION_KINDS}."
    )


def generate_augmentation_showcase(
    img_rgb: np.ndarray,
    size: int = 128,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate a standard dictionary of preprocessed and augmented variants for visualization."""
    rgb = ensure_uint8_rgb(img_rgb)
    resized = resize_image(rgb, size=size)
    return {
        "original": rgb.copy(),
        "resized": resized,
        "hsv": rgb_to_hsv(resized),
        "gray": rgb_to_gray(resized),
        "rotate_15": rotate_image(resized, angle=15.0),
        "horizontal_flip": horizontal_flip(resized),
        "scale_zoom": scale_image(resized, scale=1.2),
        "gaussian_noise": add_gaussian_noise(resized, sigma=15.0, seed=seed),
        "gaussian_blur": gaussian_blur(resized, ksize=5 if size >= 96 else 3, sigma=1.5 if size >= 96 else 1.0),
        "contrast_percentile": contrast_stretch(resized, method="percentile"),
        "contrast_clahe": contrast_stretch(resized, method="clahe"),
        "contrast_shift": adjust_contrast_brightness(resized, alpha=1.35, beta=25.0),
    }


__all__ = [
    "PERTURBATION_KINDS",
    "add_gaussian_noise",
    "adjust_contrast_brightness",
    "affine_augment",
    "apply_perturbation",
    "contrast_stretch",
    "ensure_uint8_rgb",
    "gaussian_blur",
    "generate_augmentation_showcase",
    "horizontal_flip",
    "hsv_to_rgb",
    "resize_image",
    "rgb_to_gray",
    "rgb_to_hsv",
    "rotate_image",
    "scale_image",
]
