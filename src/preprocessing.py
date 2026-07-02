"""Image loading and CLIP embedding.

The baseline models operate on frozen CLIP image embeddings rather than raw
pixels: it is cheap, reproducible, and a strong feature extractor for a small
weakly-labeled dataset. Torch / transformers are imported lazily so that the
audit code (which needs neither) stays importable in a minimal environment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .utils import get_logger

logger = get_logger()

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"

_CLIP_CACHE = {}


def load_image(path_or_file) -> Image.Image:
    """Open an image as RGB from a path or a file-like object."""
    img = Image.open(path_or_file)
    return img.convert("RGB")


def _get_clip(model_name: str, device: str | None = None):
    """Load and cache a CLIP model + processor."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (model_name, device)
    if key not in _CLIP_CACHE:
        logger.info("Loading CLIP model %s on %s", model_name, device)
        model = CLIPModel.from_pretrained(model_name).to(device).eval()
        processor = CLIPProcessor.from_pretrained(model_name)
        _CLIP_CACHE[key] = (model, processor, device)
    return _CLIP_CACHE[key]


def embed_images(images, model_name: str = DEFAULT_CLIP_MODEL,
                 batch_size: int = 32, device: str | None = None,
                 normalize: bool = True) -> np.ndarray:
    """Embed a list of PIL images (or paths) into a (N, D) float32 array."""
    import torch

    model, processor, device = _get_clip(model_name, device)

    pil = [img if isinstance(img, Image.Image) else load_image(img) for img in images]
    feats = []
    for i in range(0, len(pil), batch_size):
        batch = pil[i:i + batch_size]
        inputs = processor(images=batch, return_tensors="pt").to(device)
        with torch.no_grad():
            f = model.get_image_features(**inputs)
        # transformers >=5 may return a ModelOutput rather than a bare tensor;
        # the projected image embedding lives in image_embeds / pooler_output.
        if not isinstance(f, torch.Tensor):
            f = getattr(f, "image_embeds", None) or getattr(f, "pooler_output", None)
            if f is None:
                raise TypeError("get_image_features returned no embedding tensor")
        if normalize:
            f = f / f.norm(dim=-1, keepdim=True)
        feats.append(f.cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0)


def embed_paths(paths, model_name: str = DEFAULT_CLIP_MODEL, batch_size: int = 32,
                device: str | None = None, normalize: bool = True,
                skip_missing: bool = True):
    """Embed images given file paths.

    Returns (embeddings, valid_mask) where valid_mask marks which input paths
    were successfully loaded (missing/corrupt files are skipped when
    `skip_missing` is True).
    """
    from .utils import resolve_image_path

    paths = [resolve_image_path(p) for p in paths]
    valid_mask = np.array([p.exists() for p in paths])
    if not skip_missing and not valid_mask.all():
        missing = [str(p) for p, ok in zip(paths, valid_mask) if not ok][:5]
        raise FileNotFoundError(f"Missing image files, e.g. {missing}")

    good_paths = [p for p, ok in zip(paths, valid_mask) if ok]
    if not good_paths:
        dim = 512  # ViT-B/32 default
        return np.zeros((0, dim), dtype=np.float32), valid_mask
    emb = embed_images(good_paths, model_name=model_name, batch_size=batch_size,
                       device=device, normalize=normalize)
    return emb, valid_mask


def embed_single(image, model_name: str = DEFAULT_CLIP_MODEL,
                 device: str | None = None, normalize: bool = True) -> np.ndarray:
    """Embed one image (PIL or path) into a (D,) vector."""
    emb = embed_images([image], model_name=model_name, device=device, normalize=normalize)
    return emb[0]
