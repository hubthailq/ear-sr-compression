"""Viewer study (P9): build a self-contained HTML page and analyse the answer sheets.

Two parts:
- 'ref'   : the ground truth is in the middle; question "which image is closer to the middle one" (fidelity).
- 'noref' : no ground truth (real small images); question "which image is clearer" (preference).

Viewers do not see model names: the HTML page holds random trial codes only; the decoding
table (trial code -> left model, right model) is a separate file, NOT sent to viewers.
The order of questions is shuffled for each viewer (in the browser); the left and right
positions are drawn at random when the page is built.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#777;color:#fff;text-align:center}
#top{padding:10px 16px;background:#333;font-size:15px}
#q{font-size:20px;margin:14px 0 6px}
#row{display:flex;justify-content:center;align-items:flex-start;gap:24px;flex-wrap:wrap;padding:8px}
figure{margin:0}
img{image-rendering:pixelated;image-rendering:crisp-edges;background:#777;display:block;border:3px solid transparent}
figure.pick img{cursor:pointer}
figure.pick img:hover{border-color:#ffd54a}
figcaption{font-size:14px;margin-top:4px}
button{font-size:16px;padding:8px 18px;margin:8px;cursor:pointer}
input{font-size:16px;padding:6px}
#end{display:none;padding:30px;font-size:18px}
</style></head><body>
<div id="top"><span id="prog"></span></div>
<div id="start" style="padding:30px;font-size:17px">
<p>__INTRO__</p>
<p>Viewer code: <input id="vid" placeholder="e.g. V01"></p>
<p>Click the image you choose, or use the ← and → keys. There is no time limit. Keep the browser zoom unchanged (100%).</p>
<button onclick="begin()">Start</button></div>
<div id="main" style="display:none"><div id="q"></div><div id="row"></div></div>
<div id="end">Done. Thank you.<br><button onclick="save()">Download the answer sheet (.json)</button>
<p style="font-size:14px">Send the downloaded file to the organiser.</p></div>
<script>
const TRIALS = __TRIALS__;
const STUDY = "__STUDY__";
const Q = {ref: "Which image is CLOSER to the middle one?", noref: "Which image is CLEARER?"};
let order = [], i = 0, ans = [], t0 = 0, viewer = "";
function shuffle(a){for(let k=a.length-1;k>0;k--){const j=Math.floor(Math.random()*(k+1));[a[k],a[j]]=[a[j],a[k]];}return a;}
function fig(src, cap, side){const f=document.createElement("figure");const im=document.createElement("img");
  im.src=src;im.width=TRIALS[order[i]].w;im.height=TRIALS[order[i]].h;f.appendChild(im);
  const c=document.createElement("figcaption");c.textContent=cap;f.appendChild(c);
  if(side){f.className="pick";im.onclick=()=>choose(side);}return f;}
function show(){const t=TRIALS[order[i]];document.getElementById("prog").textContent="Question "+(i+1)+" / "+order.length;
  document.getElementById("q").textContent=Q[t.part];const r=document.getElementById("row");r.innerHTML="";
  r.appendChild(fig(t.left,"Left (←)","L"));if(t.ref){r.appendChild(fig(t.ref,"Original",null));}
  r.appendChild(fig(t.right,"Right (→)","R"));t0=performance.now();}
function choose(side){ans.push({trial:TRIALS[order[i]].id,choice:side,ms:Math.round(performance.now()-t0),pos:i});
  i++;if(i<order.length){show();}else{document.getElementById("main").style.display="none";
  document.getElementById("end").style.display="block";}}
function begin(){viewer=document.getElementById("vid").value.trim();if(!viewer){document.getElementById("vid").focus();return;}
  order=shuffle([...TRIALS.keys()]);document.getElementById("start").style.display="none";
  document.getElementById("main").style.display="block";show();}
document.addEventListener("keydown",e=>{if(document.getElementById("main").style.display==="none")return;
  if(e.key==="ArrowLeft")choose("L");if(e.key==="ArrowRight")choose("R");});
function save(){const blob=new Blob([JSON.stringify({study:STUDY,viewer:viewer,date:new Date().toISOString(),
  screen:[screen.width,screen.height,window.devicePixelRatio],answers:ans},null,1)],{type:"application/json"});
  const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="answers_"+STUDY+"_"+viewer+".json";a.click();}
</script></body></html>
"""


def _data_uri(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img[:, :, ::-1])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def build_study(items: list[dict], pairs: list[tuple[str, str]], out_html: str | Path, out_key: str | Path,
                study: str = "earsr", zoom: int = 2, seed: int = 0, title: str = "Image quality study",
                intro: str = "Each question shows two images. Choose according to the question at the top of the page.") -> pd.DataFrame:
    """``items``: each is {'key': image id, 'part': 'ref' | 'noref', 'ref': uint8 image or None,
    'outputs': {model name: uint8 image}}. ``pairs``: the model pairs to compare.
    Images are shown at integer zoom ``zoom``, without interpolation (image-rendering: pixelated).
    Returns the decoding table (also written to ``out_key``).
    """
    rng = np.random.default_rng(seed)
    trials, key_rows = [], []
    for it in items:
        if it["part"] not in ("ref", "noref"):
            raise ValueError("part must be 'ref' or 'noref'")
        if it["part"] == "ref" and it.get("ref") is None:
            raise ValueError(f"{it['key']}: part 'ref' needs a ground-truth image")
        for a, b in pairs:
            if a not in it["outputs"] or b not in it["outputs"]:
                continue
            ia, ib = it["outputs"][a], it["outputs"][b]
            if ia.shape != ib.shape or (it.get("ref") is not None and it["ref"].shape != ia.shape):
                raise ValueError(f"{it['key']}: the images of one question must have the same size")
            swap = bool(rng.random() < 0.5)
            left, right = (b, a) if swap else (a, b)
            tid = hashlib.sha1(f"{study}|{seed}|{it['key']}|{a}|{b}".encode()).hexdigest()[:10]
            trials.append({"id": tid, "part": it["part"], "w": ia.shape[1] * zoom, "h": ia.shape[0] * zoom,
                           "left": _data_uri(it["outputs"][left]), "right": _data_uri(it["outputs"][right]),
                           "ref": _data_uri(it["ref"]) if it["part"] == "ref" else None})
            key_rows.append({"trial": tid, "image": it["key"], "subject": it.get("subject", ""), "part": it["part"],
                             "left": left, "right": right, "pair": f"{a}|{b}"})
    if not trials:
        raise ValueError("no question could be built (check the model names in pairs)")
    html = (HTML.replace("__TRIALS__", json.dumps(trials)).replace("__STUDY__", study)
            .replace("__TITLE__", title).replace("__INTRO__", intro))
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    Path(out_html).write_text(html, encoding="utf-8")
    key = pd.DataFrame(key_rows)
    Path(out_key).parent.mkdir(parents=True, exist_ok=True)
    key.to_csv(out_key, index=False)
    return key


def load_answers(files: list, key: pd.DataFrame) -> pd.DataFrame:
    """Join the answer sheets with the decoding table. Column ``chose_a`` = 1 if the viewer chose
    the first model of the pair 'a|b'."""
    rows = []
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for a in d["answers"]:
            rows.append({"viewer": d["viewer"], "trial": a["trial"], "choice": a["choice"], "ms": a.get("ms")})
    ans = pd.DataFrame(rows)
    if ans.empty:
        raise ValueError("there are no answers")
    if ans.duplicated(["viewer", "trial"]).any():
        raise ValueError("one viewer answered a question twice (duplicate viewer code?)")
    m = ans.merge(key, on="trial", how="left")
    if m.pair.isna().any():
        raise ValueError("some answers do not match the decoding table (wrong key file?)")
    a_model = m.pair.str.split("|").str[0]
    chosen = np.where(m.choice == "L", m.left, m.right)
    m["chose_a"] = (chosen == a_model).astype(int)
    return m


def analyze(m: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """For each (part, pair): fraction choosing the first model, 95% confidence interval by
    bootstrap over VIEWERS (the independent unit), and a sign test on each viewer's
    fraction. Also the fraction choosing the left image (check of position bias)."""
    from scipy.stats import binomtest

    rng = np.random.default_rng(seed)
    out = []
    for (part, pair), g in m.groupby(["part", "pair"]):
        per = g.groupby("viewer").chose_a.agg(["sum", "count"])
        k = len(per)
        idx = rng.integers(0, k, size=(n_boot, k))
        s, c = per["sum"].values, per["count"].values
        boots = s[idx].sum(1) / c[idx].sum(1)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        rate = per["sum"] / per["count"]
        n_pos, n_neg = int((rate > 0.5).sum()), int((rate < 0.5).sum())
        p_sign = binomtest(n_pos, n_pos + n_neg, 0.5).pvalue if n_pos + n_neg else 1.0
        a, b = pair.split("|")
        out.append({"part": part, "model_a": a, "model_b": b, "n_viewers": k, "n_answers": int(c.sum()),
                    "n_images": int(g.image.nunique()), "pref_a": float(s.sum() / c.sum()), "lo": float(lo),
                    "hi": float(hi), "ci_excludes_half": bool(lo > 0.5 or hi < 0.5), "p_sign_viewers": float(p_sign),
                    "left_rate": float((g.choice == "L").mean())})
    return pd.DataFrame(out)


def metric_agreement(m: pd.DataFrame, metric_by_model: dict, lower_is_better: bool = True) -> dict:
    """Fraction of images on which a metric (e.g. LPIPS) and the majority of viewers choose the same.
    ``metric_by_model``: dict (image, model) -> metric value. Tied images are dropped."""
    agree = n = 0
    for (image, pair), g in m.groupby(["image", "pair"]):
        a, b = pair.split("|")
        if (image, a) not in metric_by_model or (image, b) not in metric_by_model:
            continue
        share = g.chose_a.mean()
        if share == 0.5:
            continue
        va, vb = metric_by_model[(image, a)], metric_by_model[(image, b)]
        if va == vb:
            continue
        metric_a = (va < vb) if lower_is_better else (va > vb)
        agree += int(metric_a == (share > 0.5))
        n += 1
    return {"n_pairs": n, "agreement": agree / n if n else float("nan")}
