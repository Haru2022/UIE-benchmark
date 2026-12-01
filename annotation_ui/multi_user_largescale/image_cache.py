"""Shared display-image cache used by the UI and offline preparation."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw, ImageFont


TASK1_IMAGE_SIDE = 512
PAIR_IMAGE_SIDE = 512


def cache_path(source, label=None, *, size=None, cache_dir):
    """Compute the existing UI cache filename without creating any files."""
    source = Path(source)
    stat = source.stat()
    key = f"{source.resolve()}:{stat.st_mtime_ns}:{stat.st_size}:{label or ''}:size={size}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:24]
    return Path(cache_dir) / f"image_{digest}.png"


def display_copy(source, label=None, *, size=None, cache_dir):
    """Return the same anonymous, optionally squared/labeled image as the UI."""
    source = Path(source)
    cache_dir = Path(cache_dir)
    destination = cache_path(source, label, size=size, cache_dir=cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    with Image.open(source) as original:
        picture = original.convert("RGB")
    if size is not None:
        picture = picture.resize((size, size), Image.Resampling.LANCZOS)
    if label:
        draw = ImageDraw.Draw(picture)
        font_size = max(18, picture.width // 12)
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()
        pad = max(4, font_size // 3)
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        draw.rectangle((0, 0, right - left + 2 * pad, bottom - top + 2 * pad),
                       fill="black")
        draw.text((pad - left, pad - top), label, font=font, fill="yellow")
    descriptor, temporary = tempfile.mkstemp(suffix=".png", dir=cache_dir)
    os.close(descriptor)
    try:
        os.chmod(temporary, 0o666)
        # PNG remains lossless; lower compression avoids spending CPU on smaller
        # cache files while leaving every displayed pixel unchanged.
        picture.save(temporary, compress_level=1)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination
