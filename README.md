# Efficient super-resolution of small compressed ear images

Code for the paper *Efficient Super-Resolution of Small Compressed Ear Images: Compression Error, Image Content and
Training Degradation* (Thai Le Quang, Vinh Truong Hoang).

The code measures where published efficient super-resolution (SR) models fall below bicubic interpolation on small
JPEG-compressed ear images and decomposes their error into an interpolation part and a compression part. It also
fine-tunes an efficient network over the JPEG range read from the target files and evaluates identification on real
small ear images.

The per-image result files and the trained weights are archived separately (see *Results and weights* below).

## Installation

```bash
pip install -r requirements.txt
bash scripts/get_weights.sh        # published weights of the evaluated models, into ./weights
python scripts/check_data.py       # checks the dataset layout under data/raw
```

Python 3.10 or later and PyTorch are required. LPIPS and DISTS are computed when their packages are installed.

## Data

The datasets are not redistributed; obtain them from their providers and place them under `data/raw/`. AMI can be
downloaded from its website; AWEx is provided by the University of Ljubljana on request, under a licence agreement for
non-commercial research.

| Dataset | Use | Layout |
|---|---|---|
| AMI ear database | benchmark with near-clean ground truth, fine-tuning | `data/raw/AMI/` |
| EarVN1.0 | in-the-wild benchmark, degradation measurement, identification | `data/raw/EarVN1.0/<subject>/<image>` |
| AWEx (extended Annotated Web Ears) | in-the-wild benchmark and identification, never used for training | `data/raw/awex/<subject>/<image>` |
| DIV2K validation | natural-image control | `data/raw/DIV2K_valid_HR/` |

The subject-wise splits used in the paper are in `splits/` (five AMI folds and the EarVN1.0 subject roles), and the
measured degradation parameters are in `configs/degrade_estimated.json`. `docs/DATA_AND_OUTPUTS.md` describes the
layout of inputs and outputs.

## Reproducing the experiments

The commands below are run from the repository root on a machine with a GPU. Each script documents its options at the
top of the file; files that already exist are skipped, so a script can be resumed.

1. **Published models on small ear images** (no training): benchmark construction, JPEG levels, input sizes,
   in-the-wild sets, natural-image control, order of degradations and other codecs.
   ```bash
   bash scripts/run_stage1.sh data/raw/AMI data/raw/DIV2K_valid_HR
   bash scripts/run_wild_t2.sh
   bash scripts/run_ami48.sh
   bash scripts/run_div2k_control.sh
   bash scripts/run_div2k_lowq.sh            # bicubic only, JPEG 30-50 on DIV2K
   bash scripts/run_jpeg_grid.sh
   bash scripts/run_order_control.sh
   bash scripts/run_codec.sh
   ```
2. **Measured compression range and fine-tuning** (SPAN and DISP, five folds; RRDB and SwinIR-light under the same
   recipe; extra seeds).
   ```bash
   python scripts/fit_degradation.py --help        # reads JPEG levels from the files of real small ear images
   python scripts/jpeg_quality_survey.py           # JPEG levels of every small EarVN1.0 image
   bash scripts/make_n2b_jobs.sh jobs/n2b.txt && python scripts/run_queue.py jobs/n2b.txt
   bash scripts/make_n2c_jobs.sh jobs/n2c.txt && python scripts/run_queue.py jobs/n2c.txt
   bash scripts/make_final_jobs.sh jobs/final.txt && python scripts/run_queue.py jobs/final.txt
   bash scripts/make_rrdb_jobs.sh && python scripts/run_queue.py jobs/rrdb.txt
   bash scripts/make_swinir_jobs.sh && python scripts/run_queue.py jobs/swinir.txt
   bash scripts/run_seeds.sh
   ```
3. **Scoring the fine-tuned models and published alternatives.**
   ```bash
   bash scripts/score_n2.sh
   bash scripts/run_review.sh
   bash scripts/score_swinir.sh
   ```
4. **Identification on real small ear images.**
   ```bash
   bash scripts/run_recog.sh                 # recognisers trained on large images
   bash scripts/run_recog_upscaled.sh        # main protocol: one recogniser per upscaling method
   METHODS="bsrnet realesrnet fbcnn_span_ch48 rrdb_est" bash scripts/run_recog_upscaled.sh
   bash scripts/run_recog_synth2.sh          # synthesised probes
   bash scripts/run_awex_recompress.sh       # AWEx probes recompressed at JPEG 75
   bash scripts/run_recog_strong.sh          # DINOv2 recogniser, both protocols (needs timm)
   ```
5. **Identification curves.** `scripts/recog_curves.py` computes CMC and TAR@FAR from the stored similarity scores.
6. **Latency on a smartphone.** `scripts/export_coreml.py` converts the models to Core ML; `deploy_ios/README.md`
   describes the measurement with the Xcode performance report.

Every training run passes a brightness stress test at the end (`earsr/eval/stress.py`); runs are logged in
`results/runs.csv`.

## Results and weights

The per-image result files (`results/`) and the trained weights are archived at:
**https://doi.org/10.5281/zenodo.25768907**. Unpack `earsr_results.tar.gz` and `earsr_results_add1.tar.gz` at the repository
root. The weights archive was built with `scripts/pack_weights.sh`, which collects every run that has result
files; unpacked at the repository root, `runs/<run id>/` matches the run ids in `results/`, and `MANIFEST.tsv` lists
each file with its SHA-256. The weights archive is stored in 15 parts; join them before unpacking:
`cat earsr_weights.tar.gz.part* > earsr_weights.tar.gz`.

## Licence and third-party code

The code of this repository is released under the MIT licence (`LICENSE`). The datasets and the published weights
are not covered by it and keep the terms of their providers.

The model definitions of published networks come from their authors' repositories; their licences are listed in
`docs/THIRD_PARTY.md` and the `docs/LICENSE_*` files.

## Citation

If you use this code, please cite the paper (reference to be added on publication).
