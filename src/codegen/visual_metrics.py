"""
ISSUE-041 (GitHub #42): the comparison half of the correction loop.

Two questions are asked here, and they are deliberately separate:

  * **How different do the two pictures look?** — a global number, so a loop can decide "is this
    candidate better than the last one" without knowing anything about the layout.
  * **What is different, and where?** — a per-node answer, so a correction can be aimed at one
    component instead of rewriting a page. This is the half that `data-uir-id` (ISSUE-054) exists
    for: the browser hands back a box per node, and the box is compared with that node's UIR bounds.

The second question is the useful one: "42% similar" does not tell a model what to change, and a
correction loop fed only a scalar does what any model does with a vague brief — rewrites everything
and regresses what was already right.

Metrics come in two families, and they are not treated the same:

  * deterministic, numpy-only, always available: SSIM over the two images, and the element matching
    that produces the per-node diffs. These decide the aim of a correction.
  * learned (LPIPS, CLIP, DreamSim): they need torch and a checkpoint, they are slow, and they
    answer "does it look right" rather than "what is off". They arrive through the `DeepMetrics`
    seam, are allowed to be absent (`unavailable` is recorded, never faked as a 0), and DreamSim is
    only asked at the accept/reject decision — a loop that scores every intermediate candidate with
    three transformer backbones spends its whole budget on embeddings.

Nothing here decides *how* to fix anything: that is ISSUE-042.
"""

import io
import json
import logging
import math
import socket
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

# A box is (x, y, w, h) in pixels, the same shape the UIR uses (`BoundingBox.to_dict()`).
Box = Tuple[float, float, float, float]

# Equal weights, as the issue specifies; UQ-05 calibrates them against 20-30 hand-labelled pairs.
# A weight is only used when the metric actually produced a number, so an uninstalled engine neither
# drags the score down nor inflates its share.
DEFAULT_WEIGHTS = {
    "ssim": 1.0,          # global structure: cheap, dense, and sensitive to layout
    "elements": 1.0,      # per-node: the part a correction can act on
    "lpips": 1.0,         # perceptual, patch-based
    "clip": 1.0,          # global semantic sanity
}

# A node whose box moved or resized by this fraction of its own size is worth mentioning at all.
DISCREPANCY_FLOOR = 0.02
# ...and one that moved by this much is worth correcting first.
DISCREPANCY_LOUD = 0.10


# --- boxes -------------------------------------------------------------------


def box_from_dict(value: Mapping[str, float]) -> Box:
    """`{"x", "y", "w", "h"}` → a tuple. Accepts the UIR's own spelling."""
    return (float(value["x"]), float(value["y"]), float(value["w"]), float(value["h"]))


def area(box: Box) -> float:
    return max(0.0, box[2]) * max(0.0, box[3])


def iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    union = area(a) + area(b) - overlap
    return overlap / union if union > 0 else 0.0


def scale_boxes(boxes: Mapping[str, Box], source: Tuple[int, int],
                target: Tuple[int, int]) -> Dict[str, Box]:
    """UIR bounds are in source-image pixels; the screenshot is in viewport pixels.

    The two axes are scaled independently on purpose: comparing a 1170×2532 phone screenshot with a
    1280×800 render means the aspect ratios differ, and scaling both axes by the width would push
    every lower box off the page and blame the components for it.
    """
    sx = target[0] / source[0] if source[0] else 1.0
    sy = target[1] / source[1] if source[1] else 1.0
    return {node: (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) for node, b in boxes.items()}


# --- per-node diffs ----------------------------------------------------------


@dataclass(frozen=True)
class NodeDiscrepancy:
    """What is off about one node, in units its own component can act on."""

    node_id: str
    iou: float
    dx: float          # fraction of the reference box's width
    dy: float          # fraction of its height
    dw: float          # relative size change; +0.2 = 20% too wide
    dh: float

    @property
    def magnitude(self) -> float:
        """One number for ranking: the largest of the four, so a single bad axis is not averaged away."""
        return max(abs(self.dx), abs(self.dy), abs(self.dw), abs(self.dh), 1.0 - self.iou)

    @property
    def loud(self) -> bool:
        return self.magnitude >= DISCREPANCY_LOUD

    def describe(self) -> str:
        parts = []
        if abs(self.dx) >= DISCREPANCY_FLOOR:
            parts.append(f"{self.dx:+.0%} horizontally")
        if abs(self.dy) >= DISCREPANCY_FLOOR:
            parts.append(f"{self.dy:+.0%} vertically")
        if abs(self.dw) >= DISCREPANCY_FLOOR:
            parts.append(f"{self.dw:+.0%} wide")
        if abs(self.dh) >= DISCREPANCY_FLOOR:
            parts.append(f"{self.dh:+.0%} tall")
        return ", ".join(parts) or "placement is right"

    def to_dict(self) -> Dict[str, object]:
        return {"node_id": self.node_id, "iou": round(self.iou, 4), "dx": round(self.dx, 4),
                "dy": round(self.dy, 4), "dw": round(self.dw, 4), "dh": round(self.dh, 4),
                "magnitude": round(self.magnitude, 4), "loud": self.loud}


def compare_box(node_id: str, reference: Box, candidate: Box) -> NodeDiscrepancy:
    """The gap between where a node should be and where the browser put it."""
    rx, ry, rw, rh = reference
    cx, cy, cw, ch = candidate
    return NodeDiscrepancy(
        node_id=node_id,
        iou=iou(reference, candidate),
        dx=(cx - rx) / rw if rw else 0.0,
        dy=(cy - ry) / rh if rh else 0.0,
        dw=(cw - rw) / rw if rw else 0.0,
        dh=(ch - rh) / rh if rh else 0.0,
    )


@dataclass(frozen=True)
class MatchResult:
    pairs: Dict[str, NodeDiscrepancy]        # node id -> its diff
    missing: Tuple[str, ...]                # in the UIR, absent from the render
    extra: Tuple[str, ...]                  # rendered, not in the UIR (a wrapper the model invented)

    @property
    def score(self) -> float:
        """1.0 when every node matched well; unmatched nodes cost more than a sloppy match."""
        if not self.pairs and not self.missing and not self.extra:
            return 1.0
        matched = sum(max(0.0, 1.0 - d.magnitude) for d in self.pairs.values())
        total = len(self.pairs) + len(self.missing) + len(self.extra)
        return matched / total if total else 1.0

    def ranked(self) -> List[NodeDiscrepancy]:
        return sorted(self.pairs.values(), key=lambda d: (-d.magnitude, d.node_id))

    @property
    def counts(self) -> Dict[str, int]:
        """How the assignment ended: `score` alone hides whether 1 of 1 or 1 of 40 nodes matched."""
        return {"matched": len(self.pairs), "missing": len(self.missing), "extra": len(self.extra)}


def _cost(reference: Box, candidate: Box) -> float:
    """Assignment cost: how badly these two boxes disagree. 0 = same box, 1 = no overlap at all."""
    return 1.0 - iou(reference, candidate)


def match_boxes(reference: Mapping[str, Box],
                candidate: Mapping[str, Box], *, iou_floor: float = 0.0) -> MatchResult:
    """Pair the nodes the browser reported with the nodes the UIR asked for.

    Paired by geometry with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`, which
    is a Jonker-Volgenant implementation) rather than by order: a component that was inserted in the
    middle of a page shifts every index after it, so index pairing would report ten wrong diffs and
    hide the one real problem.

    Ids are *not* used for pairing even though they exist: if the ids line up the result is the same
    and cheap, but when a node is missing the ids let the assignment skip it instead of silently
    pairing it with a neighbour and inventing a diff.

    A pair needs *some* overlap to be a pair (`iou_floor`). The assignment is forced to produce
    `min(n, m)` pairs, so without the floor a node that was deleted and an unrelated element that
    appeared elsewhere are reported as one node that "moved 600px" — a correction is then sent to
    move the wrong component instead of adding the missing one. Below the floor both sides are
    reported honestly: one `missing`, one `extra`.

    Text and colour are part of what "the same element" means, and they are cheap to add here, but
    they belong to the UIR side (`text`, `style.hints`); this function keeps to geometry so a caller
    with richer UIR data can layer those signals on top without changing this contract.
    """
    ref_ids = sorted(reference)
    cand_ids = sorted(candidate)
    if not ref_ids or not cand_ids:
        return MatchResult(pairs={}, missing=tuple(ref_ids), extra=tuple(cand_ids))

    from scipy.optimize import linear_sum_assignment

    costs = np.array([[_cost(reference[r], candidate[c]) for c in cand_ids] for r in ref_ids])
    rows, cols = linear_sum_assignment(costs)

    pairs: Dict[str, NodeDiscrepancy] = {}
    used_ref, used_cand = set(), set()
    for row, col in zip(rows, cols):
        node = ref_ids[row]
        other = cand_ids[col]
        if iou(reference[node], candidate[other]) <= iou_floor:
            # The assignment had to pair them; geometry says they are not the same element.
            continue
        pairs[node] = compare_box(node, reference[node], candidate[other])
        used_ref.add(node)
        used_cand.add(other)
    return MatchResult(pairs=pairs,
                       missing=tuple(n for n in ref_ids if n not in used_ref),
                       extra=tuple(n for n in cand_ids if n not in used_cand))


# --- the pictures ------------------------------------------------------------


def to_gray(image: np.ndarray) -> np.ndarray:
    """Luma on a 0-255 scale — SSIM is computed on luminance, not on the channels separately.

    The 0-255 range matters and is not cosmetic: `C1 = (0.01 * 255)^2` assumes it. A float image in
    0..1 handed in unchanged scored **0.998 for two completely different pictures** — every
    difference smaller than the stabilising constant. Normalising here means a caller can pass a
    uint8 PNG or a `skimage`-style float without silently getting a perfect score.
    """
    array = np.asarray(image)
    if array.dtype.kind == "f":
        peak = float(np.nanmax(array)) if array.size else 0.0
        if 0.0 < peak <= 1.5:
            array = array * 255.0
    if array.ndim == 2:
        return array.astype(np.float32)
    rgb = array[:, :, :3].astype(np.float32)
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def ssim(reference: np.ndarray, candidate: np.ndarray, *, sigma: float = 1.5) -> float:
    """Mean SSIM over a Gaussian window (Wang et al. 2004), on luminance.

    Written here rather than pulled from a package because the loop needs one number with no
    surprises: a metric that changes behaviour when a dependency updates makes a threshold
    meaningless. `C1`/`C2` use the standard `(0.01 * L)^2` and `(0.03 * L)^2` with `L = 255`.
    """
    a = to_gray(np.asarray(reference))
    b = to_gray(np.asarray(candidate))
    if a.shape != b.shape:
        raise ValueError(f"SSIM needs two images of the same size, got {a.shape} and {b.shape}")

    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    def blur(x: np.ndarray) -> np.ndarray:
        try:
            import cv2

            return cv2.GaussianBlur(x, (0, 0), sigma)
        except ImportError:                                # pragma: no cover - cv2 is in requirements
            return _box_blur(x, 5)

    mu_a, mu_b = blur(a), blur(b)
    sigma_a = blur(a * a) - mu_a * mu_a
    sigma_b = blur(b * b) - mu_b * mu_b
    sigma_ab = blur(a * b) - mu_a * mu_b

    numerator = (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    denominator = (mu_a ** 2 + mu_b ** 2 + c1) * (sigma_a + sigma_b + c2)
    return float(np.clip(np.mean(numerator / denominator), -1.0, 1.0))


def _gabor_bank_2d(
    height: int,
    width: int,
    *,
    orientations: int,
    scales: int,
) -> List[np.ndarray]:
    """Build a 2D frequency-domain log-Gabor filter bank."""
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    radius = np.hypot(fx, fy)
    theta = np.arctan2(fy, fx)

    # Avoid log(0) at DC and zero out the DC component explicitly.
    safe_radius = np.where(radius > 0.0, radius, 1.0)
    sigma_f = 0.55
    sigma_theta = math.pi / max(orientations, 1) / 1.2

    filters: List[np.ndarray] = []
    for s in range(scales):
        center_freq = 0.35 / (2.0 ** s)
        radial = np.exp(-0.5 * (np.log(safe_radius / center_freq) / math.log(sigma_f)) ** 2)
        radial[0, 0] = 0.0
        for o in range(orientations):
            angle = o * math.pi / max(orientations, 1)
            dtheta = np.arctan2(np.sin(theta - angle), np.cos(theta - angle))
            angular = np.exp(-0.5 * (dtheta / sigma_theta) ** 2)
            filters.append(radial * angular)
    return filters


def cw_ssim(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    orientations: int = 4,
    scales: int = 3,
    k: float = 0.01,
) -> float:
    """Complex Wavelet SSIM (Sampat et al. 2009) using a 2D log-Gabor filter bank."""
    a = to_gray(np.asarray(reference))
    b = to_gray(np.asarray(candidate))
    if a.shape != b.shape:
        raise ValueError(f"CW-SSIM needs two images of the same size, got {a.shape} and {b.shape}")

    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)

    from scipy.ndimage import uniform_filter

    win = max(3, min(7, min(a.shape)))
    scores: List[float] = []
    for filt in _gabor_bank_2d(a.shape[0], a.shape[1], orientations=orientations, scales=scales):
        ca = np.fft.ifft2(fa * filt)
        cb = np.fft.ifft2(fb * filt)
        cross = ca * np.conj(cb)
        cross_re = uniform_filter(cross.real, size=win, mode="nearest")
        cross_im = uniform_filter(cross.imag, size=win, mode="nearest")
        mag_cross = np.hypot(cross_re, cross_im)
        pow_a = uniform_filter(ca.real ** 2 + ca.imag ** 2, size=win, mode="nearest")
        pow_b = uniform_filter(cb.real ** 2 + cb.imag ** 2, size=win, mode="nearest")
        subband = (2.0 * mag_cross + k) / (pow_a + pow_b + k)
        scores.append(float(np.mean(subband)))

    return float(np.clip(np.mean(scores) if scores else 1.0, 0.0, 1.0))


def _box_blur(image: np.ndarray, size: int) -> np.ndarray:   # pragma: no cover - fallback only
    kernel = np.ones((size, size), dtype=np.float32) / (size * size)
    padded = np.pad(image, size // 2, mode="edge")
    out = np.zeros_like(image, dtype=np.float32)
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            out[y, x] = float((padded[y:y + size, x:x + size] * kernel).sum())
    return out


# --- learned metrics ---------------------------------------------------------


class DeepMetrics(Protocol):
    """The seam for LPIPS / CLIP / DreamSim.

    `lpips` and `clip` are asked per comparison; `dreamsim` only at the accept/reject decision,
    which is what keeps an iteration from paying for three backbones.
    """

    def lpips(self, reference: np.ndarray, candidate: np.ndarray) -> float: ...

    def clip(self, reference: np.ndarray, candidate: np.ndarray) -> float: ...

    def dreamsim(self, reference: np.ndarray, candidate: np.ndarray) -> float: ...


class TorchDeepMetrics:
    """Lazy-loading PyTorch implementation of ``DeepMetrics`` (LPIPS, CLIP, DreamSim)."""

    def __init__(self, device: Optional[str] = None) -> None:
        if device is not None:
            self.device = device
        else:
            try:
                import torch

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self.device = "cpu"
        self._lpips_model: Optional[object] = None
        self._clip_bundle: Optional[Tuple[object, object]] = None
        self._dreamsim_bundle: Optional[Tuple[object, object]] = None

    @staticmethod
    def _to_pil(image: np.ndarray):
        from PIL import Image

        arr = np.asarray(image)
        if arr.dtype.kind == "f":
            peak = float(np.nanmax(arr)) if arr.size else 0.0
            scale = 255.0 if peak <= 1.5 else 1.0
            arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        return Image.fromarray(arr[:, :, :3])

    def _to_lpips_tensor(self, image: np.ndarray):
        import torch

        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        arr = arr[:, :, :3]
        peak = float(np.nanmax(arr)) if arr.size else 0.0
        if peak > 1.5:
            arr = arr / 255.0
        arr = arr * 2.0 - 1.0
        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
        return tensor.to(self.device)

    def lpips(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        import lpips as lpips_pkg
        import torch

        if self._lpips_model is None:
            model = lpips_pkg.LPIPS(net="alex")
            self._lpips_model = model.to(self.device).eval()
        with torch.no_grad():
            dist = self._lpips_model(
                self._to_lpips_tensor(reference),
                self._to_lpips_tensor(candidate),
            )
        return float(np.clip(1.0 - float(dist.item()), 0.0, 1.0))

    def _ensure_clip(self):
        if self._clip_bundle is not None:
            return self._clip_bundle
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        self._clip_bundle = (model.to(self.device).eval(), preprocess)
        return self._clip_bundle

    def encode_clip_image(self, image: np.ndarray) -> np.ndarray:
        """Return L2-normalized 1-D float32 CLIP image embedding via _to_pil."""
        import torch

        model, preprocess = self._ensure_clip()
        tensor = preprocess(self._to_pil(image)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = model.encode_image(tensor)
            norm = feat.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            feat = feat / norm
        vec = feat.squeeze(0).detach().cpu().numpy().astype(np.float32)
        vec_norm = float(np.linalg.norm(vec))
        if vec_norm > 0.0:
            vec = (vec / vec_norm).astype(np.float32)
        return vec

    def clip(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        feat_a = self.encode_clip_image(reference)
        feat_b = self.encode_clip_image(candidate)
        cos = float(np.dot(feat_a, feat_b))
        return float(np.clip((cos + 1.0) / 2.0, 0.0, 1.0))

    def dreamsim(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        import dreamsim as dreamsim_pkg
        import torch

        if self._dreamsim_bundle is None:
            model, preprocess = dreamsim_pkg.dreamsim(pretrained=True, device=self.device)
            self._dreamsim_bundle = (model.eval(), preprocess)
        model, preprocess = self._dreamsim_bundle
        img_a = preprocess(self._to_pil(reference)).to(self.device)
        img_b = preprocess(self._to_pil(candidate)).to(self.device)
        with torch.no_grad():
            dist = model(img_a, img_b)
        return float(np.clip(1.0 - float(dist.item()), 0.0, 1.0))


class RemoteDeepMetrics:
    """Lean stdlib HTTP client implementing ``DeepMetrics`` against ``/v1/metrics/deep``."""

    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        timeout_s: float = 60.0,
    ) -> None:
        resolved_url = (base_url or "").strip().rstrip("/")
        if not resolved_url:
            raise ValueError("RemoteDeepMetrics requires a non-empty base_url.")
        self.base_url = resolved_url
        self.api_key = (api_key or "").strip() or None
        self.timeout_s = float(timeout_s)
        self._last_pair_key: Optional[Tuple[bytes, bytes]] = None
        self._last_pair_scores: Optional[Dict[str, float]] = None

    @staticmethod
    def _encode_png(image: np.ndarray) -> bytes:
        pil_img = TorchDeepMetrics._to_pil(image)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()

    def _fetch_scores(self, reference: np.ndarray, candidate: np.ndarray) -> Dict[str, float]:
        ref_bytes = self._encode_png(reference)
        cand_bytes = self._encode_png(candidate)
        cache_key = (ref_bytes, cand_bytes)
        if self._last_pair_key == cache_key and self._last_pair_scores is not None:
            return self._last_pair_scores

        boundary = f"----MirrorUIMetrics{uuid.uuid4().hex}"
        chunks = [
            f"--{boundary}\r\n".encode("utf-8"),
            b'Content-Disposition: form-data; name="reference"; filename="reference.png"\r\n',
            b"Content-Type: image/png\r\n\r\n",
            ref_bytes,
            b"\r\n",
            f"--{boundary}\r\n".encode("utf-8"),
            b'Content-Disposition: form-data; name="candidate"; filename="candidate.png"\r\n',
            b"Content-Type: image/png\r\n\r\n",
            cand_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode("utf-8"),
        ]
        body = b"".join(chunks)
        url = f"{self.base_url}/v1/metrics/deep"
        headers = {
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                detail = ""
            if exc.code == 401:
                raise RuntimeError(
                    f"Remote deep metrics authentication failed (HTTP 401) at {url}: "
                    f"check API key configuration. {detail}".strip()
                ) from exc
            raise RuntimeError(
                f"Remote deep metrics server error (HTTP {exc.code}) at {url}: "
                f"{detail or exc.reason}"
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise RuntimeError(
                f"Remote deep metrics request timed out after {self.timeout_s}s at {url}"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise RuntimeError(
                    f"Remote deep metrics request timed out after {self.timeout_s}s at {url}"
                ) from exc
            raise RuntimeError(
                f"Remote deep metrics request failed at {url}: {exc.reason}"
            ) from exc

        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Remote deep metrics server returned invalid JSON from {url}: {exc}"
            ) from exc

        if not isinstance(payload, dict):
            raise RuntimeError(
                f"Unexpected response from remote deep metrics at {url}: expected JSON object."
            )
        scores = {
            "lpips": float(payload["lpips"]),
            "clip": float(payload["clip"]),
        }
        self._last_pair_key = cache_key
        self._last_pair_scores = scores
        return scores

    def lpips(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        return self._fetch_scores(reference, candidate)["lpips"]

    def clip(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        return self._fetch_scores(reference, candidate)["clip"]

    def dreamsim(self, reference: np.ndarray, candidate: np.ndarray) -> float:
        raise NotImplementedError("DreamSim is not served by /v1/metrics/deep.")


def build_deep_metrics(device: Optional[str] = None) -> TorchDeepMetrics:
    """Factory for the default ``TorchDeepMetrics`` backend."""
    return TorchDeepMetrics(device=device)


UNAVAILABLE = "unavailable"


# --- the score ---------------------------------------------------------------


@dataclass(frozen=True)
class ComparisonResult:
    """The composite and, separately, the numbers it was made of."""

    composite: float
    metrics: Dict[str, Optional[float]]         # per metric; None = not available on this machine
    weights: Dict[str, float]
    matching: MatchResult
    threshold: float
    warnings: Tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.composite >= self.threshold

    @property
    def loud(self) -> List[NodeDiscrepancy]:
        return [d for d in self.matching.ranked() if d.loud]

    def brief(self, limit: int = 5) -> str:
        """One paragraph a correction planner can act on — nodes, not adjectives."""
        if not self.loud and not self.matching.missing:
            return f"score {self.composite:.3f} (threshold {self.threshold:.2f}): nothing loud to fix"
        lines = [f"score {self.composite:.3f} (threshold {self.threshold:.2f})"]
        lines.extend(f"! {w}" for w in self.warnings)
        for d in self.loud[:limit]:
            lines.append(f"- {d.node_id}: {d.describe()}")
        for node in self.matching.missing:
            # Two different problems look identical from here: the component was not rendered, or it
            # was rendered without a `data-uir-id` tag. Saying which one is a guess; saying "no box"
            # is a fact, and it points at the right next question.
            lines.append(f"- {node}: no box in the render (not rendered, or not tagged)")
        return "\n".join(lines)

    def to_state(self) -> Dict[str, object]:
        return {
            "visual_composite": round(self.composite, 4),
            "visual_metrics": {k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in self.metrics.items()},
            "visual_threshold": self.threshold,
            "visual_discrepancies": [d.to_dict() for d in self.matching.ranked()],
            "visual_counts": self.matching.counts,
            "visual_missing_nodes": list(self.matching.missing),
            "visual_extra_nodes": list(self.matching.extra),
            "visual_warnings": list(self.warnings),
        }


@dataclass
class VisualComparator:
    """Stateful on purpose: this is what makes "DreamSim once per iteration" a fact, not a hope.

    `compare()` runs every iteration and never touches DreamSim. `decide()` is the accept/reject
    check and is the only caller of it. `dreamsim_calls` is there so a test can assert the budget
    instead of trusting the code reading.
    """

    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    threshold: float = 0.85
    deep: Optional[DeepMetrics] = None
    dreamsim_calls: int = 0

    def compare(self, reference: np.ndarray, candidate: np.ndarray, *,
                reference_boxes: Optional[Mapping[str, Box]] = None,
                candidate_boxes: Optional[Mapping[str, Box]] = None) -> ComparisonResult:
        return self._score(reference, candidate, reference_boxes, candidate_boxes, decide=False)

    def decide(self, reference: np.ndarray, candidate: np.ndarray, *,
               reference_boxes: Optional[Mapping[str, Box]] = None,
               candidate_boxes: Optional[Mapping[str, Box]] = None) -> ComparisonResult:
        return self._score(reference, candidate, reference_boxes, candidate_boxes, decide=True)

    def compare_arrays(self, reference: np.ndarray, candidate: np.ndarray, *,
                       reference_boxes: Optional[Mapping[str, Box]] = None,
                       candidate_boxes: Optional[Mapping[str, Box]] = None,
                       warnings: Sequence[str] = (), decide: bool = False) -> ComparisonResult:
        """Same as `compare()`/`decide()`, for a caller that already knows something is off.

        `warnings` exists for the one thing this module cannot fix: two images with different aspect
        ratios. The pixel metric needs them on the same grid, so the candidate gets stretched — and
        a stretched render scores against a picture that was never on screen. The number is still
        produced (it is the best available), but it travels with the reason not to trust it alone.
        """
        scorer = self.decide if decide else self.compare
        result = scorer(reference, candidate, reference_boxes=reference_boxes,
                        candidate_boxes=candidate_boxes)
        if not warnings:
            return result
        return ComparisonResult(composite=result.composite, metrics=result.metrics,
                                weights=result.weights, matching=result.matching,
                                threshold=result.threshold, warnings=tuple(warnings))

    def _score(self, reference, candidate, reference_boxes, candidate_boxes, *,
               decide: bool) -> ComparisonResult:
        reference = np.asarray(reference)
        candidate = np.asarray(candidate)
        matching = match_boxes(reference_boxes or {}, candidate_boxes or {})

        metrics: Dict[str, Optional[float]] = {
            "ssim": ssim(reference, candidate),
            "cw_ssim": cw_ssim(reference, candidate),
        }
        if reference_boxes and candidate_boxes:
            metrics["elements"] = matching.score
        else:
            # No boxes means no per-node answer; the composite must not pretend the geometry was fine.
            metrics["elements"] = None

        metrics.update(self._deep(reference, candidate, decide=decide))

        used = {k: w for k, w in self.weights.items() if metrics.get(k) is not None}
        total = sum(used.values())
        if not used or total <= 0:
            composite = float(metrics.get("ssim") or 0.0)
        else:
            composite = sum(metrics[k] * w for k, w in used.items()) / total

        return ComparisonResult(composite=float(np.clip(composite, 0.0, 1.0)), metrics=metrics,
                                weights=dict(self.weights), matching=matching,
                                threshold=self.threshold)

    def _deep(self, reference, candidate, *, decide: bool) -> Dict[str, Optional[float]]:
        if self.deep is None:
            return {"lpips": None, "clip": None, "dreamsim": None}
        out: Dict[str, Optional[float]] = {
            "lpips": self._safe(self.deep.lpips, reference, candidate),
            "clip": self._safe(self.deep.clip, reference, candidate),
        }
        if decide:
            self.dreamsim_calls += 1
            out["dreamsim"] = self._safe(self.deep.dreamsim, reference, candidate)
        else:
            out["dreamsim"] = None
        return out

    @staticmethod
    def _safe(metric, reference, candidate) -> Optional[float]:
        """A metric that raises is recorded as unavailable — never as a silent zero."""
        try:
            return float(metric(reference, candidate))
        except Exception as exc:                            # pragma: no cover - engine-specific
            log.warning("a deep metric failed and is recorded as unavailable: %s", exc)
            return None
