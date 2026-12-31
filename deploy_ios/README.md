# Measuring latency on an iPhone with Xcode

Device: iPhone 12 Pro Max (A14 chip), iOS 18.7.8. Mac: Xcode 26.3. Input 68×48 (height × width), one image at a time, ×4.

17 models (the 16 PSNR models of the paper and BSRGAN) are converted to Core ML and checked against PyTorch before the
measurement. Button names in Xcode may differ slightly between versions.

## 1. Convert the models (on macOS)

```bash
# once: a separate environment on the Python 3.9 of Xcode (coremltools does not run fully on Python 3.14)
/usr/bin/python3 -m venv .venv-coreml
.venv-coreml/bin/python -m pip install "torch==2.7.*" coremltools numpy opencv-python-headless
# convert: writes deploy_ios/models/<name>.mlpackage and index.json (with the comparison against PyTorch)
.venv-coreml/bin/python scripts/export_coreml.py
```

The models of the paper use exactly the architectures of `span_ch48` and `disp26` and differ only in their weights, so
their latency is the same. To measure with the weights of the paper, copy a run from the training machine and convert it:

```bash
R=N2_span-zero+xearvn_pub_rand_x4_hrall_est_f2
rsync -av --include='config.json' --include='ckpt/' --include='ckpt/best.pt' --exclude='*' \
      <user>@<training machine>:<path>/earsr_rt/runs/$R/ runs/$R/
.venv-coreml/bin/python scripts/export_coreml.py --models --runs runs/$R
```

## 2. Prepare the iPhone

- Connect it to the Mac with a cable, unlock it and tap "Trust" if asked.
- Turn on Developer Mode: Settings → Privacy & Security → Developer Mode (the phone restarts).
- Turn off Low Power Mode, charge above 50% and let the phone cool down (not right after gaming or recording video).

## 3. Measure each model in Xcode

Three main models: `span_ch48` and `disp26` (the two backbones of the paper) and `bsrgan` (a large, slow reference).
Six runs, about 15 minutes. The other models are optional; start with `edsr_baseline`, `swinir_light`, `rrdb_psnr`.

1. In Finder, open `deploy_ios/models/` and double-click `span_ch48.mlpackage`. Xcode opens the model.
2. Select the **Performance** tab.
3. Click **+** (new performance report). Choose the iPhone as the device (not "My Mac"). Click Next.
4. Under **Compute Units** choose **CPU Only**. Click **Run Test** and wait until it finishes.
5. Note two numbers: **Prediction** (median, ms) and **Load** (median, ms).
6. Create a second report for the same model with Compute Units set to **All**. Note the same two numbers, and check in
   the report where the operations run (Neural Engine, GPU or CPU).
7. Wait about a minute for the phone to cool down, then continue with the next model.

## 3b. Restore then upscale

```bash
.venv-coreml/bin/python scripts/export_coreml.py --models fbcnn_span_ch48 span_ch48 --precision fp32
```

FBCNN does not convert correctly to FP16, so this chain is measured in FP32 (`fbcnn_span_ch48_fp32.mlpackage`, 276 MB);
SPAN is also exported in FP32 (`span_ch48_fp32.mlpackage`) for a comparison at the same precision. Measure both as in
section 3, CPU Only and All. For the large model, wait until Xcode has compiled it before running, and let the phone cool
down between the two measurements.

## 4. Enter the numbers in results/latency_ios.csv

The file already has the rows; fill in the `median_ms` column (and `load_ms`, `note` if any). Leave unmeasured rows
empty. For example:

```
span_ch48,cpu,7.42,35.1,iPhone 12 Pro Max,A14 Bionic,18.7.8,26.3,2026-10-08,
span_ch48,all,1.95,120.4,iPhone 12 Pro Max,A14 Bionic,18.7.8,26.3,2026-10-08,all on the Neural Engine
```

(These two rows illustrate the format; they are not measurements.)

## 5. If Xcode does not run the measurement

- The iPhone is not in the device list: open Xcode → Window → Devices and Simulators and check that it is "Connected".
- Xcode asks for an account: Xcode → Settings → Accounts, add an Apple ID (a free one is enough).
- The performance report gives only the median, not the 95th percentile. Report the median and say so.
- If it still does not work, the fallback is a small benchmarking app, or a measurement on Android following
  `docs/ANDROID.md`.
