"""Corruption models in k-space and the metrics used to score their damage.

The idea this library demonstrates: in MRI reconstruction, the *structure* of a
corruption, not just its severity, decides the character of the failure. Two
corruptions that remove the same fraction of k-space energy can produce very
different images, and an aggregate metric like PSNR often cannot tell them
apart, while SSIM can. This module gives you the corruptions and both metrics
so you can see that gap directly.

Everything is numpy only. No data files, no network, no external models.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# k-space transforms
# ---------------------------------------------------------------------------


def to_kspace(image: np.ndarray) -> np.ndarray:
    """Centered 2D FFT of a real image."""
    return np.fft.fftshift(np.fft.fft2(image))


def from_kspace(k: np.ndarray) -> np.ndarray:
    """Inverse of :func:`to_kspace`, returning the real magnitude image."""
    return np.abs(np.fft.ifft2(np.fft.ifftshift(k)))


# ---------------------------------------------------------------------------
# corruptions: each takes k-space and a mask fraction, returns corrupted k-space
# ---------------------------------------------------------------------------


def _rng(seed: int | None) -> np.random.Generator:
    return np.random.default_rng(seed)


def line_dropout(k: np.ndarray, fraction: float, seed: int | None = 0) -> np.ndarray:
    """Zero out whole phase-encode lines (rows).

    This is the structured corruption. It removes entire lines of k-space, which
    is what a dropped readout or a bad coil element looks like, and it tends to
    produce coherent ghosting and streaks rather than uniform noise.
    """
    k = k.copy()
    rows = k.shape[0]
    n = int(round(fraction * rows))
    if n <= 0:
        return k
    idx = _rng(seed).choice(rows, size=n, replace=False)
    k[idx, :] = 0
    return k


def random_dropout(k: np.ndarray, fraction: float, seed: int | None = 0) -> np.ndarray:
    """Zero out individual k-space points at random (unstructured).

    ``fraction`` is the fraction of points removed. Note this is not the same
    energy as :func:`line_dropout` at the same fraction, because random points
    are mostly low energy while whole lines include the high energy center. Use
    :func:`energy_matched_random` for a fair, energy-matched control.
    """
    k = k.copy()
    mask = _rng(seed).random(k.shape) < fraction
    k[mask] = 0
    return k


def removed_energy(original: np.ndarray, corrupted: np.ndarray) -> float:
    """Fraction of k-space energy removed, in [0, 1]."""
    e0 = float(np.sum(np.abs(original) ** 2))
    if e0 <= 0:
        return 0.0
    lost = float(np.sum(np.abs(original) ** 2 - np.abs(corrupted) ** 2))
    return lost / e0


def energy_matched_random(k: np.ndarray, target_energy: float, seed: int | None = 0) -> np.ndarray:
    """Randomly drop points until roughly ``target_energy`` fraction is removed.

    This is the honest control for :func:`line_dropout`: it removes the same
    share of total k-space energy, just spread incoherently instead of in whole
    lines. Comparing the two isolates the effect of corruption *structure* from
    corruption *severity*.
    """
    g = _rng(seed)
    flat = np.abs(k.ravel()) ** 2
    total = float(flat.sum())
    if total <= 0:
        return k.copy()

    order = g.permutation(flat.size)
    out = k.copy().ravel()
    acc = 0.0
    budget = target_energy * total
    for idx in order:
        if acc >= budget:
            break
        acc += flat[idx]
        out[idx] = 0
    return out.reshape(k.shape)


def gaussian_noise(k: np.ndarray, fraction: float, seed: int | None = 0) -> np.ndarray:
    """Add complex Gaussian noise scaled to a fraction of mean magnitude."""
    scale = fraction * float(np.mean(np.abs(k)))
    g = _rng(seed)
    noise = g.normal(0, scale, k.shape) + 1j * g.normal(0, scale, k.shape)
    return k + noise


CORRUPTIONS = {
    "line_dropout": line_dropout,
    "random_dropout": random_dropout,
    "gaussian_noise": gaussian_noise,
}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def _normalize(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-12:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    """Peak signal to noise ratio in dB, on images normalized to [0, 1]."""
    r, t = _normalize(reference), _normalize(test)
    mse = float(np.mean((r - t) ** 2))
    if mse < 1e-12:
        return float("inf")
    return 10.0 * np.log10(1.0 / mse)


def ssim(reference: np.ndarray, test: np.ndarray, window: int = 7) -> float:
    """Mean structural similarity over sliding windows, images in [0, 1].

    A compact SSIM built on a uniform window. Good enough to show the structural
    sensitivity that distinguishes coherent from incoherent corruption; it is
    not meant to replace a full Gaussian-window implementation.
    """
    r, t = _normalize(reference), _normalize(test)
    c1, c2 = 0.01 ** 2, 0.03 ** 2

    def windows(a: np.ndarray) -> np.ndarray:
        from numpy.lib.stride_tricks import sliding_window_view

        return sliding_window_view(a, (window, window))

    wr, wt = windows(r), windows(t)
    mu_r = wr.mean(axis=(-1, -2))
    mu_t = wt.mean(axis=(-1, -2))
    var_r = wr.var(axis=(-1, -2))
    var_t = wt.var(axis=(-1, -2))
    cov = (wr * wt).mean(axis=(-1, -2)) - mu_r * mu_t

    num = (2 * mu_r * mu_t + c1) * (2 * cov + c2)
    den = (mu_r ** 2 + mu_t ** 2 + c1) * (var_r + var_t + c2)
    return float(np.mean(num / den))


# ---------------------------------------------------------------------------
# the point: where the two metrics disagree
# ---------------------------------------------------------------------------


def evaluate(reference: np.ndarray, corrupted_image: np.ndarray) -> dict:
    """Return PSNR, SSIM, and a normalized SSIM drop for one corrupted image."""
    base_ssim = ssim(reference, reference)
    s = ssim(reference, corrupted_image)
    return {
        "psnr_db": psnr(reference, corrupted_image),
        "ssim": s,
        "ssim_drop": base_ssim - s,
    }


def disagreement(reference: np.ndarray, image_a: np.ndarray, image_b: np.ndarray) -> dict:
    """Quantify how much two corrupted images look alike to PSNR but not SSIM.

    Returns the PSNR gap and the SSIM gap between the two corrupted images. When
    PSNR gap is small but SSIM gap is large, the two failures are nearly
    indistinguishable to PSNR yet clearly different structurally: the effect the
    library exists to make visible.
    """
    ea = evaluate(reference, image_a)
    eb = evaluate(reference, image_b)
    return {
        "a": ea,
        "b": eb,
        "psnr_gap_db": abs(ea["psnr_db"] - eb["psnr_db"]),
        "ssim_gap": abs(ea["ssim"] - eb["ssim"]),
    }
