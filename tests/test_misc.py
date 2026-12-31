import cv2
import numpy as np
import pytest
import torch

from earsr.data import wild
from earsr.degrade.fit_estimated import jpeg_quality_from_file, ks_distance, noise_sigma_immerkaer, sharpness
from earsr.eval.complexity import count_flops, count_params, ntire_efficiency_score
from earsr.models.optional.heads import AuxStructureHead, TwoHeadGated, gate_label
from earsr.models.span import SPAN
from earsr.models.variants import build_span_variant


def test_flops_probe_scaling_is_exact_for_conv_nets():
    m = SPAN(feature_channels=8, n_blocks=2, deploy=True)
    a = count_flops(m, (128, 128), probe_hw=(32, 32))
    b = count_flops(m, (128, 128), probe_hw=None)
    assert a["flops"] == b["flops"] and not a["flops_partial"]
    assert count_params(SPAN(deploy=True)) == 426288


def test_ntire_score_is_monotone():
    base = dict(base_runtime=10.0, base_flops=20.0, base_params=0.3)
    assert ntire_efficiency_score(5, 10, 0.2, **base) < ntire_efficiency_score(10, 20, 0.3, **base)
    assert abs(ntire_efficiency_score(10, 20, 0.3, **base) - np.e ** 2) < 1e-9


def test_gate_identities_and_aux_head_is_removable():
    """Gate 1 gives exactly the fidelity head, gate 0 exactly the texture head; the auxiliary head
    is not on the path to the output image."""
    torch.manual_seed(0)
    bb = build_span_variant("zero").eval()
    m = TwoHeadGated(bb).eval()
    x = torch.rand(1, 3, 12, 10)
    with torch.no_grad():
        out, f_s, f_t, g = m(x, return_all=True)
        assert out.shape == (1, 3, 48, 40) and g.shape == (1, 1, 48, 40)
        assert torch.equal(m(x, gate=1.0), f_s) and torch.equal(m(x, gate=0.0), f_t)
        assert torch.allclose(f_s, bb(x))  # the fidelity head is the original backbone
        m.gate_bias = 50.0
        assert torch.allclose(m(x), f_s, atol=1e-5)  # shift the gate towards fidelity
        aux = AuxStructureHead(bb.feature_channels, n_maps=5)
        assert aux(bb.forward_features(x)).shape == (1, 5, 12, 10)
    hr = f_s.clone()
    lab = gate_label(f_s, f_s + 0.1, hr, tau=0.01)
    assert lab.mean() == 1.0  # the texture head is worse by more than τ everywhere: keep the fidelity head
    assert gate_label(f_s, f_s, hr, tau=0.01).mean() == 0.0


def test_jpeg_quality_and_noise_estimation(tmp_path):
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 256, (96, 96, 3), dtype=np.uint8), (0, 0), 2.0)
    for q in (30, 75, 90):
        p = tmp_path / f"{q}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, q])
        assert jpeg_quality_from_file(p) == q
    assert jpeg_quality_from_file(tmp_path / "missing.jpg") is None
    flat = np.full((120, 120), 128.0)
    for s in (2.0, 8.0):
        assert abs(noise_sigma_immerkaer(flat + rng.normal(0, s, flat.shape)) - s) < 0.15 * s
    g = img[..., 0]
    assert sharpness(cv2.GaussianBlur(g, (0, 0), 2.0)) < sharpness(g)
    assert ks_distance([1, 2, 3], [1, 2, 3]) == 0 and ks_distance([0, 0], [1, 1]) == 1


def test_wild_selection_and_roles(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "raw"
    def save(subj, name, hw, seed):
        (root / subj).mkdir(parents=True, exist_ok=True)
        r = np.random.default_rng(seed)
        cv2.imwrite(str(root / subj / name), cv2.GaussianBlur(r.integers(0, 256, (*hw, 3), dtype=np.uint8), (0, 0), 3))
    save("s1", "a.png", (300, 220), 1)
    save("s1", "dup.png", (300, 220), 1)       # exact duplicate
    save("s1", "small.png", (150, 120), 2)      # too small for safety margin 2 at size 96
    save("s2", "wide.png", (200, 900), 3)       # unusual aspect ratio
    save("s2", "b.png", (260, 200), 4)
    rows = wild.scan(root)
    keep, drop = wild.select(rows, tier=96, safety=2.0)
    assert sorted(r["path"] for r in keep) == ["s1/a.png", "s2/b.png"]
    why = {r["path"]: r["why"] for r in drop}
    assert "duplicate" in why["s1/dup.png"] and "short side" in why["s1/small.png"] and "aspect ratio" in why["s2/wide.png"]
    man = wild.build_hr(root, keep, tmp_path / "out", 96, "toy")
    assert man.exists() and len(man.read_text().splitlines()) == 3


def test_wild_reads_png_with_opaque_alpha(tmp_path):
    """The AWE and CVLE parts of AWEx are 4-channel PNGs with an opaque alpha: they must be read with the correct RGB pixels.
    Images with transparent regions are rejected (no background is composited)."""
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 256, (40, 30, 3), dtype=np.uint8)
    (tmp_path / "s").mkdir()
    cv2.imwrite(str(tmp_path / "s" / "rgb.png"), bgr)
    cv2.imwrite(str(tmp_path / "s" / "opaque.png"), np.dstack([bgr, np.full((40, 30), 255, np.uint8)]))
    holes = np.full((40, 30), 255, np.uint8)
    holes[:5] = 0
    cv2.imwrite(str(tmp_path / "s" / "holes.png"), np.dstack([bgr, holes]))
    cv2.imwrite(str(tmp_path / "s" / "gray.png"), bgr[..., 0])
    rows = {r["path"]: r for r in wild.scan(tmp_path)}
    assert rows["s/rgb.png"]["ok"] and rows["s/opaque.png"]["ok"]
    assert rows["s/opaque.png"]["sha1"] == rows["s/rgb.png"]["sha1"]          # same content after dropping alpha
    assert not rows["s/holes.png"]["ok"] and "transparent" in rows["s/holes.png"]["why"]
    assert not rows["s/gray.png"]["ok"]
    img, why = wild._read(tmp_path / "s" / "opaque.png")
    assert why == "" and np.array_equal(img, bgr[:, :, ::-1])


def test_fit_estimated_recovers_blur_and_flags_grid_edges(tmp_path):
    """Blur fitting: recovers the blur level used to create the "real" images, independent of the
    order of candidates, and the diagnostics report when the optimum is at "no blur" or at the upper end of the grid."""
    from earsr.data.resize import imresize
    from earsr.degrade import ops
    from earsr.degrade.fit_estimated import fit

    rng = np.random.default_rng(0)
    large, i = [], 0
    for i in range(30):
        base = cv2.GaussianBlur(rng.integers(0, 256, (320, 260, 3), dtype=np.uint8), (0, 0), 1.2)
        p = tmp_path / f"large_{i}.png"
        cv2.imwrite(str(p), base)
        large.append(p)

    def make_real(sigma, tag):
        out = []
        for j, p in enumerate(large):
            hr = imresize(cv2.imread(str(p))[:, :, ::-1], out_size=(160, 128))
            x = ops.bicubic_down(ops.gaussian_blur(np.ascontiguousarray(hr), sigma * 2.0), 4)
            q = tmp_path / f"real_{tag}_{j}.jpg"
            cv2.imwrite(str(q), x[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            out.append(q)
        return out

    cands = ((0.0, 0.0), (0.7, 0.9), (1.9, 2.1))
    for sigma, tag, want, flags in ((0.0, "sharp", [0.0, 0.0], (True, False)), (0.8, "mid", [0.7, 0.9], (False, False)),
                                    (2.0, "blurry", [1.9, 2.1], (False, True))):
        real = make_real(sigma, tag)
        a = fit(real, large, target_short=(32, 32), blur_candidates=cands)
        b = fit(real, large, target_short=(32, 32), blur_candidates=cands[::-1])
        assert a["params"]["blur_sigma"] == want == b["params"]["blur_sigma"]
        d = a["diagnostics"]
        assert (d["best_is_no_blur"], d["best_at_upper_edge"]) == flags
        ks = lambda r: {tuple(c["blur_sigma"]): c["ks"] for c in r["diagnostics"]["blur_candidates"]}
        assert ks(a) == ks(b)                                                  # independent of the order of candidates
    roles = wild.assign_roles([f"s{i}" for i in range(20)], {"train": 0.5, "test": 0.2, "fit": 0.1, "clf": 0.1, "viewer": 0.1})
    assert len(roles) == 20 and sorted(set(roles.values())) == ["clf", "fit", "test", "train", "viewer"]
    with pytest.raises(ValueError):
        wild.assign_roles(["a", "b"], {"train": 0.5})


def test_onnx_export_matches_pytorch(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from earsr.deploy.export_onnx import export_onnx

    for mode in ("zeros", "replicate", "reflect"):
        torch.manual_seed(0)
        m = SPAN(feature_channels=8, n_blocks=2, padding_mode=mode).eval()
        info = export_onnx(m, tmp_path / f"{mode}.onnx", (17, 13))
        assert info["checked"] and info["max_abs_diff"] < 1e-4
        assert ("Pad" in info["ops"]) == (mode != "zeros")


# ----------------------------------------------------------------- brightness augmentation and the bright-image test

def _dark_images(tmp_path, n=3):
    """Dark AMI-like images: no pixel above 160."""
    rng = np.random.default_rng(0)
    paths = []
    for i in range(n):
        img = cv2.GaussianBlur(rng.integers(0, 256, (220, 160, 3), dtype=np.uint8), (0, 0), 2.0).astype(np.float64)
        img = np.round((img - img.min()) / (img.max() - img.min()) * 150).astype(np.uint8)   # range 0..150
        p = tmp_path / f"im{i}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def test_photometric_augmentation_is_off_by_default_and_deterministic(tmp_path):
    from earsr.data.datasets import SRTrainDataset, photometric_jitter

    paths = _dark_images(tmp_path)
    base = SRTrainDataset(paths, protocol="rand", patch_lr=24, seed=3)
    off = SRTrainDataset(paths, protocol="rand", patch_lr=24, seed=3, photo_prob=0.0)
    on = SRTrainDataset(paths, protocol="rand", patch_lr=24, seed=3, photo_prob=1.0)
    on2 = SRTrainDataset(paths, protocol="rand", patch_lr=24, seed=3, photo_prob=1.0)
    brightest = 0.0
    for idx in range(40):
        (l0, h0), (l1, h1), (l2, h2), (l3, h3) = base[idx], off[idx], on[idx], on2[idx]
        assert torch.equal(l0, l1) and torch.equal(h0, h1)                # off: identical samples
        assert torch.equal(l2, l3) and torch.equal(h2, h3)                # on: still deterministic in (seed, idx)
        assert l2.shape == l0.shape and h2.shape == h0.shape
        assert not torch.equal(h2, h0)
        # the LR image is made from the changed HR image: the mean brightness of the two moves together
        assert abs(float(l2.mean()) - float(h2.mean())) < 0.03
        brightest = max(brightest, float(h2.max()))
        assert float(h0.max()) <= 160 / 255 + 1e-6
    assert brightest == 1.0                                               # some samples reach 255 (burnt-out regions)
    half = SRTrainDataset(paths, protocol="rand", patch_lr=24, seed=3, photo_prob=0.5)
    changed = sum(not torch.equal(half[i][1], base[i][1]) for i in range(200))
    assert 70 < changed < 130
    img = cv2.imread(str(paths[0]))
    a = photometric_jitter(img, np.random.default_rng(1))
    assert a.dtype == np.uint8 and a.shape == img.shape and np.array_equal(a, photometric_jitter(img, np.random.default_rng(1)))
    with pytest.raises(ValueError):
        SRTrainDataset(paths, photo_prob=1.5)


def test_brightness_stress_flags_a_model_that_breaks_on_bright_images(tmp_path):
    from earsr.data.resize import imresize
    from earsr.eval.stress import brighten, brightness_stress, describe

    hrs = [cv2.imread(str(p))[:216, :160, ::-1].copy() for p in _dark_images(tmp_path, 4)]
    assert brighten(hrs[0], 1.8).max() == 255 and np.array_equal(brighten(hrs[0], 1.0), hrs[0])
    good = lambda lr: imresize(lr, 4.0)                                    # is bicubic itself: never below bicubic

    def fragile(lr):                                                       # correct on dark images, fails when there are bright pixels
        sr = imresize(lr, 4.0)
        return sr if lr.max() < 200 else np.random.default_rng(0).integers(0, 256, sr.shape, dtype=np.uint8)

    ok = brightness_stress(good, hrs, 4)
    bad = brightness_stress(fragile, hrs, 4)
    assert ok["stable"] and ok["n_broken"] == [0, 0, 0] and ok["model"] == ok["bicubic"] and ok["gap_drop"] == 0.0
    assert not bad["stable"] and bad["n_broken"][0] == 0 and bad["n_broken"][-1] == 4
    assert bad["model"][0] == ok["model"][0]                              # at gain 1.0 the two models are the same
    assert "UNSTABLE" in describe(bad) and describe(ok).startswith("STABLE")
    jp = brightness_stress(good, hrs, 4, kind="bicjpeg75")                 # runs with another degradation type
    assert jp["stable"] and jp["model"][0] < ok["model"][0]
    # uniformly below bicubic at every gain (like a model not fine-tuned on compressed images) is NOT instability
    worse = lambda lr: cv2.GaussianBlur(imresize(lr, 4.0), (0, 0), 1.0)
    w = brightness_stress(worse, hrs, 4)
    assert all(m < b for m, b in zip(w["model"], w["bicubic"])) and w["stable"] and w["gap_drop"] < 1.5
    assert bad["gap_drop"] > 10
