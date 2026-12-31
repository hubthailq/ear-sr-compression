"""Build the model, data and validation function of one fine-tuning run on ear images;
reload a model from the folder of a run."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..data.ami import read_manifest, scan_ami
from ..data.datasets import MixedDataset, SRTrainDataset
from ..data.splits import load_folds
from ..degrade.pipelines import DegradeParams
from ..device import GpuFirst, full_precision
from ..eval.metrics import crop_border, psnr, rgb_to_y
from ..io import imread_rgb, to_tensor, to_uint8
from ..models.optional.heads import TwoHeadGated
from ..models.registry import SPAN_PUB_IMG_RANGE, SPECS, SRModel, load_state
from ..models.span import SPAN, Conv3XC
from ..models.padding import ALIAS as PAD_ALIAS
from ..models.padding import set_padding_mode
from ..models.variants import arch_part, build_span_variant, has_published_channels


def _load_ckpt_model(path: str | Path) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    return sd["model"] if isinstance(sd, dict) and "model" in sd else sd


# Run ids do not allow underscores in the backbone name (earsr/runid.py), so registry models with underscores need a short name.
TRAIN_ALIAS = {"rrdb": "rrdb_psnr", "swinir": "swinir_light"}


def build_trainable(backbone: str, variant: str, pretrain: str, scale: int,
                    init_ckpt: str | Path | None = None, wdir: Path | None = None) -> nn.Module:
    """A model in training form, taking and returning tensors in [0, 1].

    backbone 'span': the configurable SPAN (``variant`` selects padding and shape).
      pretrain 'pub' is valid only when the channel and block counts match the published weights
      (48 channels, 6 blocks) and the scale is ×4. The padding mode has no parameters, so 'pub' works
      with other padding modes: a cheap test "published weights, change the padding, then
      fine-tune" (baseline and variant start from the same weights).
    other backbones: a registry model, wrapped in ``SRModel`` (which handles the value range
      and size multiple). ``variant`` accepts a padding mode only (zero, replicate,
      reflect), applied to every padded convolution of the network.
    """
    variant = arch_part(variant)
    if backbone == "span":
        net = build_span_variant(variant, scale=scale, deploy=False,
                                 img_range=SPAN_PUB_IMG_RANGE if pretrain == "pub" else 1.0)
        if pretrain == "pub":
            if not has_published_channels(variant) or scale != 4:
                raise ValueError("published weights fit the 48-channel, 6-block backbone at ×4 only; "
                                 "other shapes need init_ckpt from pre-training")
            net.load_state_dict(load_state(SPECS["span_ch48"], wdir), strict=True)
        elif pretrain != "none":
            if init_ckpt is None:
                raise ValueError(f"pretrain='{pretrain}' needs init_ckpt")
            net.load_state_dict(_load_ckpt_model(init_ckpt), strict=True)
        return net
    backbone = TRAIN_ALIAS.get(backbone, backbone)
    if backbone not in SPECS:
        raise KeyError(f"no backbone '{backbone}'")
    spec = SPECS[backbone]
    if spec.scale != scale:
        raise ValueError(f"{backbone} is a ×{spec.scale} model")
    if variant not in PAD_ALIAS:
        raise ValueError(f"backbone '{backbone}' accepts a padding mode as variant only {sorted(PAD_ALIAS)}; got '{variant}'")
    net = spec.build()
    if pretrain == "pub":
        net.load_state_dict(load_state(spec, wdir), strict=True)
    if PAD_ALIAS[variant] != "zeros":
        if not spec.local_only:
            raise ValueError(f"'{backbone}' has non-local operations; changing the padding has not been tested for this model")
        if set_padding_mode(net, variant) == 0:
            raise RuntimeError(f"no padded convolution found in '{backbone}'")
    model = SRModel(net, spec)
    if pretrain not in ("pub", "none"):
        if init_ckpt is None:
            raise ValueError(f"pretrain='{pretrain}' needs init_ckpt")
        model.load_state_dict(_load_ckpt_model(init_ckpt), strict=True)
    # published weights in merged form (SPAN with 28 and 26 channels): enable gradients on the merged convolution
    for m in model.modules():
        if isinstance(m, Conv3XC) and m.deploy:
            m.unfreeze_deploy()
    return model


def build_n3(variant: str, scale: int, backbone_ckpt: str | Path | None = None, hidden: int = 16) -> TwoHeadGated:
    """Two heads and a gate on the SPAN backbone. ``backbone_ckpt``: a fine-tuned backbone
    (required for configuration A). The texture head is initialised as a copy of the fidelity head."""
    net = build_span_variant(arch_part(variant), scale=scale, deploy=False)
    if backbone_ckpt is not None:
        net.load_state_dict(_load_ckpt_model(backbone_ckpt), strict=True)
    model = TwoHeadGated(net, hidden=hidden)
    model.head_t[0].load_state_dict(net.upsampler[0].state_dict())
    return model


def trainable_fraction(model: nn.Module) -> float:
    """Fraction of parameters with gradients, not counting the merged ``eval_conv`` of the training form."""
    tot = tr = 0
    for n, p in model.named_parameters():
        if ".eval_conv." in n and not p.requires_grad:
            continue
        tot += p.numel()
        tr += p.numel() if p.requires_grad else 0
    return tr / max(1, tot)


def ami_train_paths(ami_raw: str | Path, folds_path: str | Path, fold: int, part: str = "train") -> list[Path]:
    subj = set(load_folds(folds_path)["folds"][str(fold)][part])
    return [it.path for it in scan_ami(ami_raw) if it.subject in subj]


def make_train_set(ami_raw, folds_path, fold: int, scale: int, protocol: str, tier: int, patch_lr: int,
                   degrade_kind: str = "bic", params: DegradeParams | None = None, seed: int = 0,
                   extra_paths: list | None = None, extra_min_downscale: float = 2.0,
                   extra_prob: float | None = None, landmarks: dict | None = None, **ds_kw):
    """Training set of a fold: AMI images of the training subjects, plus (optionally) extra images.

    ``extra_paths``: non-AMI images (EarVN1.0 train group, images of the landmark set). They
    form a separate dataset with safety margin ``extra_min_downscale`` and are mixed with
    probability ``extra_prob`` (default: proportional to image count). With protocol 'native',
    extra images still use 'rand' (cropping from originals is meaningless for images of arbitrary size).
    """
    common = dict(scale=scale, patch_lr=patch_lr, tier=tier, degrade_kind=degrade_kind, params=params,
                  seed=seed, landmarks=landmarks, **ds_kw)
    ami = SRTrainDataset(ami_train_paths(ami_raw, folds_path, fold, "train"), protocol=protocol, **common)
    if not extra_paths:
        return ami
    extra = SRTrainDataset(list(extra_paths), protocol="rand" if protocol == "native" else protocol,
                           min_downscale=extra_min_downscale, **common)
    probs = None if extra_prob is None else [1.0 - extra_prob, extra_prob]
    return MixedDataset([ami, extra], probs=probs, seed=seed)


def val_pairs(bench_root: str | Path, folds_path: str | Path, fold: int, scale: int, tiers: tuple[int, ...],
              kind: str = "bic") -> list[tuple[np.ndarray, np.ndarray]]:
    """Stored (LR, HR) pairs of the validation subjects."""
    bench_root = Path(bench_root)
    subj = set(load_folds(folds_path)["folds"][str(fold)]["val"])
    pairs = []
    for r in read_manifest(bench_root / "manifest.csv"):
        if r["subject"] in subj and r["tier"] in tiers:
            lr_path = bench_root / "lr" / f"hr{r['tier']}_x{scale}_{kind}" / f"{r['subject']}_{r['view']}.png"
            pairs.append((imread_rgb(lr_path), imread_rgb(bench_root / r["file"])))
    if not pairs:
        raise RuntimeError("the validation set is empty")
    return pairs


def make_validator(bench_root: str | Path, folds_path: str | Path, fold: int, scale: int, tiers: tuple[int, ...],
                   kind: str = "bic", device: str = "cpu", metric: str = "psnr", perceptual=None):
    """A function ``validate(model) -> number`` (higher is better) on the images of the validation subjects.

    metric 'psnr': mean PSNR-Y. metric 'lpips': minus mean LPIPS (needs
    ``perceptual`` to be a ``PerceptualMetrics`` with lpips), used to choose the checkpoint
    of a perceptual model. Uses the stored HR and LR images of the benchmark, so validation
    measures exactly what the test measures, on different subjects.
    """
    pairs = val_pairs(bench_root, folds_path, fold, scale, tiers, kind)
    if metric == "lpips" and (perceptual is None or "lpips" not in perceptual.available):
        raise RuntimeError("metric='lpips' needs PerceptualMetrics with lpips")
    if metric not in ("psnr", "lpips"):
        raise ValueError("metric must be psnr or lpips")

    @torch.no_grad()
    def validate(model: nn.Module) -> float:
        dev = next(model.parameters()).device
        vals = []
        for lr, hr in pairs:
            with full_precision():   # validation measures exactly as the test does: full FP32, no TF32
                sr = to_uint8(model(to_tensor(lr).to(dev)))
            if metric == "psnr":
                vals.append(psnr(crop_border(rgb_to_y(sr), scale), crop_border(rgb_to_y(hr), scale)))
            else:
                vals.append(-perceptual(sr, hr)["lpips"])
        return float(np.mean(vals))

    return validate


# ----------------------------------------------------------------- reload from a run

def load_run_model(run_dir: str | Path, ckpt: str = "best") -> tuple[nn.Module, dict]:
    """Rebuild the model of a run (``train.py`` or ``pretrain.py``) from
    ``config.json`` and load ``ckpt/{ckpt}.pt``. Returns (model in eval mode, configuration)."""
    run_dir = Path(run_dir)
    with open(run_dir / "config.json") as f:
        cfg = json.load(f)
    ex = cfg.get("extra", {})
    for k in ("backbone", "variant", "scale"):
        if k not in ex:
            raise KeyError(f"{run_dir}/config.json lacks extra.{k}")
    kind = ex.get("model_kind", "plain")
    if kind == "n3":
        model = build_n3(ex["variant"], int(ex["scale"]))
    else:
        model = build_trainable(ex["backbone"], ex["variant"], "none", int(ex["scale"]))
    model.load_state_dict(_load_ckpt_model(run_dir / "ckpt" / f"{ckpt}.pt"), strict=True)
    return model.eval(), cfg


def predictor_from_run(run_dir: str | Path, device: str = "cpu", ckpt: str = "best",
                       gate_bias: float | None = None, gate: float | None = None):
    """The ``lr uint8 -> sr uint8`` function of a run. For N3 models: ``gate_bias``
    selects the operating point; ``gate`` = 1.0 or 0.0 forces exactly one head."""
    model, cfg = load_run_model(run_dir, ckpt)
    two_heads = isinstance(model, TwoHeadGated)
    if two_heads and gate_bias is not None:
        model.gate_bias = float(gate_bias)
    # The CPU copy is ``model``; the copy on ``device`` is a duplicate. When the GPU is out of memory, that image runs on the CPU
    # and the GPU is retried later (earsr/device.py).
    runner = GpuFirst(lambda dev: model if dev == "cpu" else copy.deepcopy(model).to(dev), device,
                      name=str(cfg.get("run_id", ""))).warm()

    @torch.no_grad()
    def predict(lr):
        with full_precision():
            if two_heads:
                return runner.run(lambda m, dev: to_uint8(m(to_tensor(lr).to(dev), gate=gate)))
            return runner.run(lambda m, dev: to_uint8(m(to_tensor(lr).to(dev))))

    predict.scale = int(cfg["extra"]["scale"])
    predict.run_id = cfg["run_id"]
    predict.model = model
    predict.runner = runner
    return predict
