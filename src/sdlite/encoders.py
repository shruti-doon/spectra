"""Frozen encoders. Run once over the data; everything downstream uses the cache.

* ``clip``    -- open_clip ViT-B-32 (LAION-2B)            image dim 512
* ``siglip``  -- google/siglip-base-patch16-224            image dim 768
* ``minilm``  -- sentence-transformers all-MiniLM-L6-v2    text dim 384
* ``hash``    -- deterministic, download-free baselines (pixel statistics /
                 hashed n-grams through a fixed random projection). Used for
                 unit tests and offline smoke runs; *not* a serious encoder.
* image ``none`` -- the "text-only" ablation: no screenshot features at all.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
from PIL import Image


def _l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def letterbox(img: Image.Image) -> Image.Image:
    """Pad to a square with the border colour.

    CLIP's default transform centre-crops, which would cut the status bar, header
    and bottom bar (e.g. a send button) off a tall phone screenshot.
    """
    img = img.convert("RGB")
    W, H = img.size
    if W == H:
        return img
    S = max(W, H)
    px = img.load()
    corners = [px[0, 0], px[W - 1, 0], px[0, H - 1], px[W - 1, H - 1]]
    fill = tuple(int(np.median([c[i] for c in corners])) for i in range(3))
    out = Image.new("RGB", (S, S), fill)
    out.paste(img, ((S - W) // 2, (S - H) // 2))
    return out


# --------------------------------------------------------------------------- #
# Text encoders
# --------------------------------------------------------------------------- #
class HashTextEncoder:
    """Feature hashing of word uni/bi-grams + char trigrams, random-sign projection."""

    name = "hash"

    def __init__(self, dim: int = 384, n_buckets: int = 1 << 15, seed: int = 0):
        self.dim = dim
        rng = np.random.default_rng(seed)
        self.proj = rng.standard_normal((n_buckets, dim)).astype(np.float32) / np.sqrt(dim)
        self.n_buckets = n_buckets

    def _feats(self, s: str) -> dict[int, float]:
        s = s.lower()
        words = re.findall(r"[a-z0-9$@.'\-]+", s)
        grams = words + [a + " " + b for a, b in zip(words, words[1:])]
        for w in words:
            w = f"#{w}#"
            grams += [w[i:i + 3] for i in range(len(w) - 2)]
        out: dict[int, float] = {}
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest()[:8], 16) % self.n_buckets
            out[h] = out.get(h, 0.0) + 1.0
        return out

    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            f = self._feats(t or "")
            if f:
                idx = np.fromiter(f.keys(), int)
                val = np.fromiter(f.values(), np.float32)
                out[i] = val @ self.proj[idx]
        return _l2(out)


class MiniLMTextEncoder:
    name = "minilm"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        texts = [t if t else "[empty]" for t in texts]
        return self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                 normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


# --------------------------------------------------------------------------- #
# Image encoders
# --------------------------------------------------------------------------- #
class HashImageEncoder:
    """Downsampled pixels + colour histogram, fixed random projection."""

    name = "hash"

    def __init__(self, dim: int = 256, seed: int = 0, res: int = 12):
        self.dim, self.res = dim, res
        n_in = res * res * 3 + 3 * 16
        rng = np.random.default_rng(seed + 1)
        self.proj = rng.standard_normal((n_in, dim)).astype(np.float32) / np.sqrt(n_in)

    def _raw(self, img: Image.Image) -> np.ndarray:
        img = img.convert("RGB")
        small = np.asarray(img.resize((self.res, self.res), Image.BILINEAR), np.float32) / 255.0
        arr = np.asarray(img.resize((48, 48)), np.float32) / 255.0
        hist = [np.histogram(arr[..., c], bins=16, range=(0, 1))[0] / arr[..., c].size for c in range(3)]
        return np.concatenate([small.reshape(-1) - 0.5, np.concatenate(hist)])

    def encode(self, images: list[Image.Image], batch_size: int = 64) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), np.float32)
        return _l2(np.stack([self._raw(i) for i in images]) @ self.proj)

    def encode_grid(self, images: list[Image.Image], grid: int, batch_size: int = 64) -> np.ndarray:
        out = []
        for img in images:
            W, H = img.size
            cells = [img.crop((int(c * W / grid), int(r * H / grid), int((c + 1) * W / grid),
                               int((r + 1) * H / grid))) for r in range(grid) for c in range(grid)]
            out.append(self.encode(cells))
        return np.stack(out) if out else np.zeros((0, grid * grid, self.dim), np.float32)


class _TorchImageEncoder:
    """Shared batching / grid pooling for transformer image backbones."""

    dim: int

    def _forward(self, pixel_batch):  # -> (pooled [B,D], tokens [B,N,D] or None)
        raise NotImplementedError

    def _prep(self, images):
        raise NotImplementedError

    def _run(self, images, batch_size, want_grid, grid=4):
        """Patch grid note: tokens cover the *letterboxed* square image."""
        import torch

        pooled, grids = [], []
        with torch.inference_mode():
            for i in range(0, len(images), batch_size):
                px = self._prep(images[i:i + batch_size])
                p, tok = self._forward(px)
                pooled.append(_l2(p.float().numpy()))
                if want_grid:
                    B, N, D = tok.shape
                    s = int(round(N ** 0.5))
                    t = tok[:, -s * s:].reshape(B, s, s, D).permute(0, 3, 1, 2)
                    g = torch.nn.functional.adaptive_avg_pool2d(t, grid)
                    grids.append(_l2(g.permute(0, 2, 3, 1).reshape(B, grid * grid, D).float().numpy()))
        P = np.concatenate(pooled) if pooled else np.zeros((0, self.dim), np.float32)
        G = np.concatenate(grids) if grids else None
        return P, G

    def encode(self, images, batch_size: int = 32) -> np.ndarray:
        return self._run(images, batch_size, False)[0]

    def encode_grid(self, images, grid: int, batch_size: int = 32) -> np.ndarray:
        return self._run(images, batch_size, True, grid)[1]


class ClipImageEncoder(_TorchImageEncoder):
    name = "clip"

    def __init__(self, arch: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        import open_clip
        import torch

        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.model.eval()
        self.model.visual.output_tokens = True
        self.dim = self.model.visual.output_dim

    def _prep(self, images):
        import torch

        return torch.stack([self.preprocess(letterbox(im)) for im in images])

    def _forward(self, px):
        pooled, tokens = self.model.visual(px)
        proj = getattr(self.model.visual, "proj", None)
        if proj is not None and tokens.shape[-1] != pooled.shape[-1]:
            tokens = tokens @ proj
        return pooled, tokens


class SiglipImageEncoder(_TorchImageEncoder):
    name = "siglip"

    def __init__(self, model: str = "google/siglip-base-patch16-224"):
        from transformers import AutoImageProcessor, SiglipVisionModel

        self.model = SiglipVisionModel.from_pretrained(model).eval()
        self.proc = AutoImageProcessor.from_pretrained(model)
        self.dim = self.model.config.hidden_size

    def _prep(self, images):
        return self.proc(images=[letterbox(im) for im in images], return_tensors="pt")["pixel_values"]

    def _forward(self, px):
        out = self.model(pixel_values=px)
        return out.pooler_output, out.last_hidden_state


def build_text_encoder(name: str):
    if name == "hash":
        return HashTextEncoder()
    if name == "minilm":
        return MiniLMTextEncoder()
    raise ValueError(f"unknown text encoder {name}")


def build_image_encoder(name: str):
    if name in ("none", "text_only", None):
        return None
    if name == "hash":
        return HashImageEncoder()
    if name == "clip":
        return ClipImageEncoder()
    if name == "siglip":
        return SiglipImageEncoder()
    raise ValueError(f"unknown image encoder {name}")


def crop_element(img: Image.Image, bbox, min_px: int = 12, pad: float = 0.1) -> Image.Image:
    W, H = img.size
    x1, y1, x2, y2 = bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H
    pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1, x2, y2 = x1 - pw, y1 - ph, x2 + pw, y2 + ph
    if x2 - x1 < min_px:
        cx = (x1 + x2) / 2
        x1, x2 = cx - min_px / 2, cx + min_px / 2
    if y2 - y1 < min_px:
        cy = (y1 + y2) / 2
        y1, y2 = cy - min_px / 2, cy + min_px / 2
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(W, max(x1 + 1, int(x2))), min(H, max(y1 + 1, int(y2)))
    return img.crop((x1, y1, x2, y2))
