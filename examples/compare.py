"""Reproduce the headline finding on a synthetic phantom, no data needed.

Run:  python examples/compare.py

It corrupts a Shepp-Logan phantom two ways that remove the same fraction of
k-space, structured line dropout and unstructured random dropout, then shows
that PSNR rates them as similar while SSIM sees the structured one as far worse.
If matplotlib is installed it also saves a side-by-side figure; if not, it just
prints the numbers.
"""

from __future__ import annotations

import kspace as ks


def main(fraction: float = 0.20) -> None:
    ref = ks.shepp_logan(256)
    k = ks.to_kspace(ref)

    k_lines = ks.line_dropout(k, fraction, seed=0)
    energy = ks.removed_energy(k, k_lines)          # how much energy the lines took
    k_rand = ks.energy_matched_random(k, energy, seed=0)  # take the same energy, at random

    lines = ks.from_kspace(k_lines)
    rand = ks.from_kspace(k_rand)

    d = ks.disagreement(ref, lines, rand)

    print(f"line dropout removed {fraction:.0%} of lines = {energy:.0%} of k-space energy")
    print(f"random control removed the same {energy:.0%} of energy, spread out\n")
    print(f"  line dropout   PSNR {d['a']['psnr_db']:6.2f} dB   SSIM {d['a']['ssim']:.3f}"
          f"   (drop {d['a']['ssim_drop']:.3f})")
    print(f"  random dropout PSNR {d['b']['psnr_db']:6.2f} dB   SSIM {d['b']['ssim']:.3f}"
          f"   (drop {d['b']['ssim_drop']:.3f})\n")
    print(f"  PSNR gap between the two: {d['psnr_gap_db']:.2f} dB")
    print(f"  SSIM gap between the two: {d['ssim_gap']:.3f}\n")

    if d["ssim_gap"] > 4 * (d["psnr_gap_db"] / 30.0):
        print("  to PSNR these two failures look nearly identical;")
        print("  to SSIM they are clearly different. corruption structure,")
        print("  not just severity, decides the character of the failure.")
    else:
        print("  try a different fraction to widen the gap.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 3, figsize=(10, 4))
        for a, img, title in zip(
            ax, [ref, lines, rand],
            ["reference", "line dropout (structured)", "random dropout (control)"],
        ):
            a.imshow(img, cmap="gray")
            a.set_title(title, fontsize=10)
            a.axis("off")
        fig.tight_layout()
        fig.savefig("comparison.png", dpi=120)
        print("  saved comparison.png")
    except Exception:
        print("  (install matplotlib to also save a side-by-side image)")


if __name__ == "__main__":
    main()
