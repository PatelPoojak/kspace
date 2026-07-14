# kspace

A small library that shows a real fact about MRI reconstruction evaluation: the
**structure** of a corruption, not just its severity, decides the character of
the failure, and an aggregate metric like PSNR often cannot tell two very
different failures apart while SSIM can.

Everything is numpy only. It ships with its own Shepp-Logan phantom, so there
are no data files, no downloads, and no models to install.

## Install

```sh
pip install -r requirements.txt
```

## The finding in one command

```sh
PYTHONPATH=. python examples/compare.py
```

```
line dropout removed 20% of lines = 52% of k-space energy
random control removed the same 52% of energy, spread out

  line dropout   PSNR  16.98 dB   SSIM 0.458   (drop 0.542)
  random dropout PSNR  16.32 dB   SSIM 0.181   (drop 0.819)

  PSNR gap between the two: 0.66 dB
  SSIM gap between the two: 0.278

  to PSNR these two failures look nearly identical;
  to SSIM they are clearly different. corruption structure,
  not just severity, decides the character of the failure.
```

Two corruptions that remove the **same fraction of k-space energy** land within
0.66 dB of each other in PSNR, so a PSNR-only report would call them equivalent.
SSIM sees a 0.278 gap, because one corruption is coherent (whole lines, which
ghost and streak) and the other is incoherent (scattered points, which blur).

## Why energy matching matters

Dropping 20% of k-space *lines* is not the same severity as dropping 20% of
k-space *points*: whole lines include the high energy center, so they remove far
more energy. Comparing them naively is unfair. `energy_matched_random` removes
the same share of total energy as the line dropout, just spread out, which
isolates the effect of corruption *structure* from corruption *severity*. That
control is the honest way to make the comparison, and it is the whole reason the
result means something.

## API

```python
import kspace as ks

img = ks.shepp_logan(256)          # synthetic phantom, no data files
k   = ks.to_kspace(img)            # centered 2D FFT

k_lines = ks.line_dropout(k, 0.2)              # structured corruption
energy  = ks.removed_energy(k, k_lines)        # how much energy that took
k_rand  = ks.energy_matched_random(k, energy)  # matched incoherent control

ks.evaluate(img, ks.from_kspace(k_lines))      # {psnr_db, ssim, ssim_drop}
ks.disagreement(img, a, b)                     # psnr_gap_db vs ssim_gap
```

Corruptions available: `line_dropout`, `random_dropout`, `energy_matched_random`,
`gaussian_noise`. All are seeded for reproducibility.

## Scope

This is a compact, self-contained demonstration on a phantom, not a benchmark
over a clinical dataset and not a full reconstruction pipeline. The SSIM here
uses a uniform window rather than the full Gaussian-window formulation. It is
built to make one effect visible and reproducible, not to certify a model.

## Tests

```sh
PYTHONPATH=. python -m pytest tests/
```
