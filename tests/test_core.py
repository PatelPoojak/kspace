import numpy as np

import kspace as ks


def test_roundtrip_is_near_lossless():
    img = ks.shepp_logan(128)
    back = ks.from_kspace(ks.to_kspace(img))
    assert np.allclose(img, back, atol=1e-8)


def test_phantom_range_and_shape():
    img = ks.shepp_logan(64)
    assert img.shape == (64, 64)
    assert img.min() >= 0.0
    assert abs(img.max() - 1.0) < 1e-9


def test_identical_images_score_perfectly():
    img = ks.shepp_logan(96)
    assert ks.ssim(img, img) > 0.999
    assert np.isinf(ks.psnr(img, img))


def test_energy_matched_control_removes_similar_energy():
    ref = ks.shepp_logan(256)
    k = ks.to_kspace(ref)
    k_lines = ks.line_dropout(k, 0.2, seed=0)
    e = ks.removed_energy(k, k_lines)
    k_rand = ks.energy_matched_random(k, e, seed=0)
    e2 = ks.removed_energy(k, k_rand)
    # the control should match the structured corruption's energy within tolerance
    assert abs(e - e2) < 0.05


def test_structured_and_random_differ_structurally_at_matched_energy():
    ref = ks.shepp_logan(256)
    k = ks.to_kspace(ref)
    k_lines = ks.line_dropout(k, 0.2, seed=0)
    e = ks.removed_energy(k, k_lines)
    lines = ks.from_kspace(k_lines)
    rand = ks.from_kspace(ks.energy_matched_random(k, e, seed=0))
    d = ks.disagreement(ref, lines, rand)
    # at matched energy, the two failures are structurally distinguishable
    assert d["ssim_gap"] > 0.02


def test_disagreement_reports_a_real_gap():
    ref = ks.shepp_logan(256)
    k = ks.to_kspace(ref)
    lines = ks.from_kspace(ks.line_dropout(k, 0.2, seed=0))
    e = ks.removed_energy(k, ks.line_dropout(k, 0.2, seed=0))
    rand = ks.from_kspace(ks.energy_matched_random(k, e, seed=0))
    d = ks.disagreement(ref, lines, rand)
    assert d["ssim_gap"] >= 0.0
    assert "psnr_gap_db" in d


def test_registry_matches_functions():
    assert ks.CORRUPTIONS["line_dropout"] is ks.line_dropout
    assert set(ks.CORRUPTIONS) == {"line_dropout", "random_dropout", "gaussian_noise"}
