"""Read one clip and render independent SVD video experiments."""

from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Clip:
    frames: list
    factors: list
    fps: float
    source_size: tuple


def _pixels(image):
    return np.uint8(np.clip(image, 0, 1) * 255 + 0.5)


def _decompose(frame):
    channels = [np.linalg.svd(frame[:, :, c], full_matrices=False) for c in range(3)]
    return tuple(np.stack([channel[i] for channel in channels]) for i in range(3))


def load_clip(path, max_side=192, max_frames=None):
    """Load frames once and cache RGB SVD for reuse by every effect."""
    path = Path(path)
    if not path.is_file() or max_side < 2 or (max_frames is not None and max_frames < 1):
        raise ValueError("Check the input file, max_side and max_frames")
    reader = imageio.get_reader(str(path), format="ffmpeg")
    frames, factors = [], []
    try:
        meta = reader.get_meta_data()
        width, height = meta["source_size"]
        small_width = max(2, 2 * round(width * min(1, max_side / max(width, height)) / 2))
        small_height = max(2, 2 * round(height * min(1, max_side / max(width, height)) / 2))
        for frame in reader:
            small = Image.fromarray(frame).convert("RGB").resize(
                (small_width, small_height), Image.Resampling.LANCZOS
            )
            rgb = np.asarray(small, dtype=np.float32) / 255
            frames.append(rgb)
            factors.append(_decompose(rgb))
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        reader.close()
    if not frames:
        raise ValueError("The input video has no readable frames")
    return Clip(frames, factors, float(meta["fps"]), (width, height))


def _reconstruct(parts, rank=None):
    u, s, vt = parts
    k = s.shape[1] if rank is None else min(int(rank), s.shape[1])
    if k < 1:
        raise ValueError("Rank must be positive")
    channels = [(u[c, :, :k] * s[c, :k]) @ vt[c, :k, :] for c in range(3)]
    return np.clip(np.stack(channels, axis=-1), 0, 1)


def _factor_view(parts, name):
    u, s, vt = parts
    height, width = u.shape[1], vt.shape[2]
    channels = []
    for c in range(3):
        if name == "Sigma":
            matrix = np.diag(np.log1p(s[c]) / np.log1p(s[c, 0]))
        else:
            positions = np.argmax(np.abs(u[c]), axis=0)
            signs = np.where(u[c, positions, np.arange(len(positions))] < 0, -1, 1)
            matrix = u[c] * signs if name == "U" else vt[c] * signs[:, None]
            scale = np.max(np.abs(matrix))
            matrix = np.full_like(matrix, 0.5) if scale == 0 else 0.5 + 0.5 * matrix / scale
        channels.append(matrix)
    view = Image.fromarray(_pixels(np.stack(channels, axis=-1)))
    return np.asarray(view.resize((width, height), Image.Resampling.NEAREST), dtype=np.float32) / 255


def _luma_only(frame, rank):
    red, green, blue = np.moveaxis(frame, -1, 0)
    y = 0.299 * red + 0.587 * green + 0.114 * blue
    cb = 0.5 + (blue - y) / 1.772
    cr = 0.5 + (red - y) / 1.402
    u, s, vt = np.linalg.svd(y, full_matrices=False)
    k = min(int(rank), len(s))
    if k < 1:
        raise ValueError("Rank must be positive")
    approx = (u[:, :k] * s[:k]) @ vt[:k, :]
    r = approx + 1.402 * (cr - 0.5)
    b = approx + 1.772 * (cb - 0.5)
    g = (approx - 0.299 * r - 0.114 * b) / 0.587
    return np.clip(np.stack((r, g, b), axis=-1), 0, 1)


def _panel(images, labels):
    panels = []
    for image, label in zip(images, labels):
        panel = Image.fromarray(_pixels(image))
        draw = ImageDraw.Draw(panel)
        draw.rectangle((0, 0, min(panel.width, 120), 18), fill="black")
        draw.text((4, 3), label, fill="white")
        panels.append(np.asarray(panel))
    return np.concatenate(panels, axis=1)


def _effect(frame, parts, name, rank, ranks, boost, red_rank, green_rank, source_size):
    if name == "rank":
        return _reconstruct(parts, rank)
    if name in {"U", "Sigma", "Vt"}:
        return _factor_view(parts, name)
    if name == "upscale":
        image = Image.fromarray(_pixels(_reconstruct(parts, rank)))
        return np.asarray(image.resize(source_size, Image.Resampling.LANCZOS))
    if name == "ranks":
        return _panel([frame] + [_reconstruct(parts, r) for r in ranks],
                      ["Original"] + [f"Rank {r}" for r in ranks])
    if name == "matrices":
        return _panel([frame] + [_factor_view(parts, n) for n in ("U", "Sigma", "Vt")],
                      ["Original", "U", "Sigma", "Vt"])
    if name == "luma":
        return _luma_only(frame, rank)
    if name == "color_compare":
        return _panel([frame, _reconstruct(parts, rank), _luma_only(frame, rank)],
                      ["Original", "SVD RGB", "SVD Y"])
    if name == "invert_first":
        return 1 - _reconstruct(parts, 1)
    if name in {"boost_mid", "color_shift"}:
        u, s, vt = parts
        changed = s.copy()
        if name == "boost_mid":
            changed[:, 10:min(15, changed.shape[1])] *= boost
        else:
            changed[2, :] = 0
            changed[0, red_rank:] = 0
            changed[1, green_rank:] = 0
        return _reconstruct((u, changed, vt))
    raise ValueError(f"Unknown effect: {name}")


def render(clip, name, path, *, rank=24, bitrate="500k", ranks=(8, 24, 64),
           boost=10.0, red_rank=5, green_rank=50):
    """Write one complete MOV for one effect."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), format="ffmpeg", mode="I", fps=clip.fps,
                            codec="libx264", bitrate=bitrate,
                            macro_block_size=1, pixelformat="yuv420p") as writer:
        for frame, parts in zip(clip.frames, clip.factors):
            result = _effect(frame, parts, name, rank, ranks, boost,
                             red_rank, green_rank, clip.source_size)
            writer.append_data(_pixels(result) if result.dtype != np.uint8 else result)
    print(f"Сохранено: {path.name} ({len(clip.frames)} кадров)")
    return path
