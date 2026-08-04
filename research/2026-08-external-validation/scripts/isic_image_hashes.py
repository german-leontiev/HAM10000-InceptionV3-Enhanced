#!/usr/bin/env python3
"""Content and perceptual hashes used by the ISIC leakage audit."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bits_to_hex(bits: np.ndarray) -> str:
    value = 0
    for bit in bits.reshape(-1):
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def dhash64(image: Image.Image) -> str:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.uint8)
    return _bits_to_hex(pixels[:, :-1] > pixels[:, 1:])


def phash64(image: Image.Image) -> str:
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coefficients = dctn(np.asarray(gray, dtype=np.float32), type=2, norm="ortho")
    low_frequency = coefficients[:8, :8]
    threshold = np.median(low_frequency.reshape(-1)[1:])
    return _bits_to_hex(low_frequency > threshold)


def center_crop(image: Image.Image, fraction: float) -> Image.Image:
    if fraction >= 1.0:
        return image
    width, height = image.size
    crop_width = max(1, round(width * fraction))
    crop_height = max(1, round(height * fraction))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    return image.crop((left, top, left + crop_width, top + crop_height))


def image_hashes(
    path: Path, max_decode_dimension: int = 0, file_sha256: str | None = None
) -> dict[str, object]:
    file_sha256 = file_sha256 or sha256_file(path)
    with Image.open(path) as source:
        original_width, original_height = source.size
        fast_decode = max_decode_dimension > 0 and max(source.size) > max_decode_dimension
        if fast_decode:
            # JPEG decoders can downsample while decoding instead of materialising a
            # 50-200 MP image. The exact byte hash above remains authoritative; the
            # reduced decode is used only for normalised/perceptual comparison.
            source.draft("RGB", (max_decode_dimension, max_decode_dimension))
        image = ImageOps.exif_transpose(source).convert("RGB")
        if fast_decode:
            pixel_sha256 = None
        else:
            pixel_digest = hashlib.sha256()
            pixel_digest.update(struct.pack(">II", original_width, original_height))
            pixel_digest.update(image.tobytes())
            pixel_sha256 = pixel_digest.hexdigest()
        normalized = image.resize((256, 256), Image.Resampling.LANCZOS)
        normalized_digest = hashlib.sha256(normalized.tobytes()).hexdigest()
        return {
            "file_sha256": file_sha256,
            "pixel_sha256": pixel_sha256,
            "normalized_sha256": normalized_digest,
            # All perceptual hashes are derived from the same canonical render.
            # Besides being much faster, this makes the algorithm independent of
            # the source image's megapixel count.
            "dhash64": dhash64(normalized),
            "phash64": phash64(normalized),
            "phash90": phash64(center_crop(normalized, 0.90)),
            "phash80": phash64(center_crop(normalized, 0.80)),
            "width": original_width,
            "height": original_height,
            "hash_profile": (
                f"fast-decode-{max_decode_dimension}-normalized-v2"
                if fast_decode
                else "full-decode-normalized-v2"
            ),
        }


def hamming64(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()
