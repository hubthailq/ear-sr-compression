#!/usr/bin/env python3
"""Train the ear recogniser used for MEASUREMENT (not a contribution of the paper).

  python scripts/train_recognizer.py --root data/raw/EarVN1.0 --roles splits/earvn_roles.json --out runs/RECOG_resnet18

Trains only on LARGE images (short side from --min-short) of subjects with role train, fit, clf. The test and viewer groups are never
used here: they are the subjects that will be scored. The network sees no small or upscaled image in training, so it does not
favour the image style of any upscaling method. Ten percent of the images of each subject are held out for monitoring.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

from earsr.io import imread_rgb  # noqa: E402
from earsr.recog.data import INPUT_HW, MEAN, STD, list_images, to_input  # noqa: E402
from earsr.recog.model import EarEmbedder, save_embedder  # noqa: E402

EVAL_ROLES = ("test", "viewer")


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, root, rows, label_of, train: bool, hw=INPUT_HW):
        import torchvision.transforms as T

        self.root, self.rows, self.label_of, self.train, self.hw = Path(root), rows, label_of, train, hw
        self.aug = T.Compose([
            T.RandomResizedCrop(hw, scale=(0.7, 1.0), ratio=(0.55, 0.9), interpolation=T.InterpolationMode.BICUBIC,
                                antialias=True),
            T.RandomHorizontalFlip(), T.ColorJitter(0.3, 0.3, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = r["arr"] if "arr" in r else imread_rgb(self.root / r["path"])
        x = self.aug(Image.fromarray(img)) if self.train else to_input(img, self.hw)
        return x, self.label_of[r["subject"]]


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    hit = n = 0
    for x, y in loader:
        hit += int((model(x.to(device)).argmax(1).cpu() == y).sum())
        n += len(y)
    return hit / max(n, 1)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--train-roles", nargs="+", default=["train", "fit", "clf"])
    ap.add_argument("--min-short", type=int, default=96)
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--init", default="imagenet", choices=["imagenet", "none"])
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=1.0,
                    help="learning rate of the backbone as lr times this factor (the embedding and classifier heads keep lr); "
                         "1.0 is the ResNet recipe of the paper, 0.1 for the DINOv2 backbone")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/RECOG_resnet18")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N images of each subject (quick try)")
    # Recogniser trained on upscaled images: adds REAL SMALL images of the training subjects themselves,
    # upscaled ×4 with exactly the method to be scored. Subjects and monitoring images are the same as in the large-image-only version.
    ap.add_argument("--sr-model", default=None, help="method that upscales the small training images (bicubic, span_ch48, ...)")
    ap.add_argument("--sr-run", nargs="+", default=None,
                    help="or run folders of train.py; with several runs (folds), image i uses run i mod n")
    ap.add_argument("--small-short", type=int, nargs=2, default=[24, 48])
    ap.add_argument("--scale", type=int, default=4)
    a = ap.parse_args(argv)
    if a.sr_model and a.sr_run:
        ap.error("only one of --sr-model and --sr-run")
    bad = set(a.train_roles) & set(EVAL_ROLES)
    if bad:
        raise SystemExit(f"STOP: roles {sorted(bad)} are the scored group and cannot be used to train the recogniser")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    all_rows = list_images(a.root, a.roles, tuple(a.train_roles), cache=out / "scan.csv")
    rows = [r for r in all_rows if r["short"] >= a.min_short]
    by = {}
    for r in rows:
        by.setdefault(r["subject"], []).append(r)
    by = {s: v[:a.limit] if a.limit else v for s, v in by.items() if len(v) >= 2}
    subjects = sorted(by)
    label_of = {s: i for i, s in enumerate(subjects)}
    rng = np.random.default_rng(a.seed)
    tr, va = [], []
    for s in subjects:
        order = rng.permutation(len(by[s]))
        n_val = max(1, len(order) // 10)
        va += [by[s][i] for i in order[:n_val]]
        tr += [by[s][i] for i in order[n_val:]]
    sr_name, n_small = None, 0
    if a.sr_model or a.sr_run:
        from earsr.eval.infer import make_predictor
        from earsr.train.finetune import predictor_from_run

        ups = [make_predictor(a.sr_model, a.scale, a.device)] if a.sr_model else \
            [predictor_from_run(r, a.device) for r in a.sr_run]
        sr_name = a.sr_model or ",".join(Path(r).name for r in a.sr_run)
        lo, hi = a.small_short
        small = [r for r in all_rows if lo <= r["short"] <= hi and r["subject"] in label_of]
        if a.limit:
            small = small[: a.limit * len(subjects)]
        for i, r in enumerate(small):   # upscale once before training; upscaled images are small and kept in memory
            tr.append(dict(r, arr=ups[i % len(ups)](imread_rgb(Path(a.root) / r["path"]))))
        n_small = len(small)
        del ups
        print(f"added {n_small} real small images of the training subjects, upscaled ×{a.scale} with {sr_name}", flush=True)
    print(f"recogniser: {len(subjects)} subjects, {len(tr)} training images, {len(va)} monitoring images "
          f"(roles {a.train_roles}, short side >= {a.min_short}); device {a.device}", flush=True)
    dl = torch.utils.data.DataLoader(TrainSet(a.root, tr, label_of, True), batch_size=a.batch_size, shuffle=True,
                                     num_workers=a.workers, drop_last=len(tr) > a.batch_size)
    dv = torch.utils.data.DataLoader(TrainSet(a.root, va, label_of, False), batch_size=128, num_workers=a.workers)
    model = EarEmbedder(len(subjects), a.arch, a.emb, a.init).to(a.device)
    bb = list(model.net.parameters())
    ids = {id(p) for p in bb}
    rest = [p for p in model.parameters() if id(p) not in ids]
    lrs = [a.lr * a.backbone_lr_mult, a.lr]
    opt = torch.optim.AdamW([{"params": bb, "lr": lrs[0]}, {"params": rest, "lr": lrs[1]}], weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lrs, total_steps=max(1, a.epochs * len(dl)))
    t0, log = time.time(), []
    for ep in range(1, a.epochs + 1):
        model.train()
        tot = n = 0
        for x, y in dl:
            x, y = x.to(a.device), y.to(a.device)
            loss = F.cross_entropy(model(x, y), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(y)
            n += len(y)
        acc = accuracy(model, dv, a.device)
        log.append({"epoch": ep, "loss": tot / max(n, 1), "val_acc": acc})
        print(f"epoch {ep}/{a.epochs}  loss {tot / max(n, 1):.4f}  val_acc {acc:.4f}", flush=True)
    info = {"subjects": subjects, "train_roles": a.train_roles, "min_short": a.min_short, "n_train": len(tr),
            "n_val": len(va), "val_acc": log[-1]["val_acc"] if log else None, "init": a.init, "epochs": a.epochs,
            "seed": a.seed, "input_hw": list(INPUT_HW), "arch": a.arch, "lr": a.lr,
            "backbone_lr_mult": a.backbone_lr_mult, "batch_size": a.batch_size, "elapsed_s": round(time.time() - t0, 1),
            "sr_train": sr_name, "n_small_upscaled": n_small}
    save_embedder(model.cpu(), out / "ckpt.pt", extra=info)
    (out / "train_log.json").write_text(json.dumps({"info": info, "log": log}, indent=1, ensure_ascii=False))
    print(f"saved {out / 'ckpt.pt'} (val_acc {info['val_acc']})")
    return info


if __name__ == "__main__":
    main()
