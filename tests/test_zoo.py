"""Tests of the model registry: strict loading of published weights and reproduction of the Set5 ×4 PSNR.

Needs EARSR_WEIGHTS and EARSR_SET5 (a folder with the Set5 HR images; files ending in
``_HR.png``, or every .png file if there is no such ending). Skipped when missing.
"""
import numpy as np
import pytest
import torch

from earsr.data.resize import imresize, modcrop
from earsr.eval.metrics import fr_metrics
from earsr.io import imread_rgb, to_tensor, to_uint8
from earsr.models.registry import SPECS, build_model

# Set5 ×4 PSNR-Y as published by the authors
# span_ch48: Table 1 of the SPAN paper (arXiv 2311.12770), row SPAN-S ×4 (48 channels, 426 thousand parameters); measured 32.2005
PUBLISHED = {"swinir_light": 32.44, "rrdb_psnr": 32.73, "span_ch48": 32.20}
# Set5 ×4 PSNR-Y measured with the code of this repository; used to detect regressions
MEASURED = {"span_ch48_t44": 32.13, "span_ch28": 31.73, "span_ch26": 31.74, "rlfn": 32.10, "efdn": 32.08,
            "safmnpp": 32.01, "smfan": 32.04, "msrresnet": 32.22, "esrgan": 30.47, "bsrgan": 27.71,
            "realesrgan": 26.62, "realesr_compact": 26.64,
            # NTIRE 2026 ESR (models of about 0.13 to 0.25 million parameters)
            "span26": 31.73, "pds26": 31.76, "pkdsr26": 31.77, "dscf26": 31.74, "disp26": 31.94, "errn26": 31.89,
            # EDSR-baseline, official weights (measured 32.096). Not in PUBLISHED because the authors
            # publish no Set5 number for the baseline version; their published number is 28.95 dB on DIV2K 0801..0900 (RGB), and
            # the project reproduces 28.96 dB.
            "edsr_baseline": 32.10}


def _set5(set5_dir, scale):
    files = sorted(set5_dir.glob("*_HR.png")) or sorted(set5_dir.glob("*.png"))
    hrs = [modcrop(imread_rgb(f), scale) for f in files]
    assert len(hrs) == 5, "Set5 must have exactly 5 images"
    return [(imresize(h, 1 / scale), h) for h in hrs]


def _psnr(name, pairs, wdir, scale=4):
    m = build_model(name, wdir=wdir)
    with torch.no_grad():
        return float(np.mean([fr_metrics(to_uint8(m(to_tensor(l))), h, scale)["psnr_y"] for l, h in pairs]))


@pytest.mark.parametrize("name", sorted(PUBLISHED))
def test_reproduces_published_psnr(name, weights_dir, set5_dir):
    if not (weights_dir / SPECS[name].weights).is_file():
        pytest.skip("weights missing")
    assert abs(_psnr(name, _set5(set5_dir, 4), weights_dir) - PUBLISHED[name]) <= 0.05


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_no_regression_against_first_measurement(name, weights_dir, set5_dir):
    if not (weights_dir / SPECS[name].weights).is_file():
        pytest.skip("weights missing")
    assert abs(_psnr(name, _set5(set5_dir, 4), weights_dir) - MEASURED[name]) <= 0.02


def test_every_spec_is_consistent():
    for n, s in SPECS.items():
        assert s.scale in (2, 4) and s.group in ("light", "mid", "upper", "perceptual") and s.weights
        assert s.objective in ("psnr", "gan")
