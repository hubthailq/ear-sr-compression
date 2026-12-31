# Third-party source code and weights

## Source code copied into the project

| File | Source | Licence | Changes |
|---|---|---|---|
| `earsr/models/zoo/rlfn.py` | github.com/Amazingren/NTIRE2024_ESR, `models/team00_RLFN.py` (RLFN, ByteDance) | MIT | none |
| `earsr/models/zoo/efdn.py` | github.com/Amazingren/NTIRE2025_ESR, `models/team00_EFDN.py` | MIT | none |
| `earsr/models/zoo/safmnpp.py` | github.com/Amazingren/NTIRE2024_ESR, `models/team23_safmnpp.py` | MIT | test snippet at the end removed |
| `earsr/models/zoo/smfan.py` | github.com/Amazingren/NTIRE2024_ESR, `models/team24_smfan.py` | MIT | test snippet at the end removed |
| `earsr/models/zoo/swinir.py` | github.com/JingyunLiang/SwinIR, `models/network_swinir.py` | Apache-2.0 | `timm` import replaced by `_timm_shim.py`; test snippet removed |

Copies of the licences: `docs/LICENSE_NTIRE_ESR_MIT.txt`, `docs/LICENSE_SwinIR_Apache2.txt`.

## Source code rewritten from the original papers

| File | Follows |
|---|---|
| `earsr/models/span.py` | SPAN, github.com/hongyuanyu/SPAN; parameter names kept, padding type and number of blocks added |
| `earsr/models/zoo/rrdbnet.py` | RRDBNet of ESRGAN (parameter names as in BasicSR) |
| `earsr/models/zoo/msrresnet.py` | MSRResNet of KAIR |
| `earsr/models/zoo/edsr.py` | EDSR-baseline, github.com/sanghyun-son/EDSR-PyTorch; parameter names kept |
| `earsr/models/zoo/srvgg.py` | SRVGGNetCompact of Real-ESRGAN |
| `earsr/data/resize.py` | the `imresize` algorithm of MATLAB; compared with the BasicSR version |

## Weights (not in the repository; download with `scripts/get_weights.sh`)

| Name in the project | File | Source |
|---|---|---|
| span_ch48 | span_ch48_x4_official.pth (`spanx4_ch48.pth` in `span.zip`; manual download from Google Drive) | github.com/hongyuanyu/SPAN, Apache-2.0 |
| span_ch48_t44 | team44_SPANx4.pth | NTIRE2025_ESR, team 44 |
| edsr_baseline | edsr_baseline_x4.pth (`edsr_baseline_x4-6b446fab.pt`) | cv.snu.ac.kr/research/EDSR, repository github.com/sanghyun-son/EDSR-PyTorch (MIT) |
| span_ch28, span_ch26 | team38_span_ch28_slim.pth, team39_spantiny_ch26_slim.pth | NTIRE2024_ESR |
| rlfn, safmnpp, smfan | team00_rlfn.pth, team23_safmnpp.pth, team24_smfan.pth | NTIRE2024_ESR |
| efdn | team00_EFDN.pth | NTIRE2025_ESR |
| msrresnet, rrdb_psnr, esrgan, bsrgan | KAIR release v1.0 | github.com/cszn/KAIR |
| realesrgan, realesrgan_x2, realesr_compact | Real-ESRGAN releases | github.com/xinntao/Real-ESRGAN |
| swinir_light, swinir_light_x2 | SwinIR release v0.0 | github.com/JingyunLiang/SwinIR |

The terms of use of each set of weights are those of its authors; see the corresponding repository.

## Data

AMI Ear Database: CC BY-NC-ND. The repository contains no AMI images and no images derived from AMI, only the script
that rebuilds them, the file list and the fold file. Reusing AMI images in figures requires permission from the authors
of the dataset.

## NTIRE 2026 Efficient SR

`earsr/models/zoo/nt26_pds.py`, `nt26_pkdsr.py`, `nt26_dscf.py`, `nt26_disp.py`, `nt26_errn2.py` are copied from
https://github.com/Amazingren/NTIRE2026_ESR (MIT licence, `docs/LICENSE_NTIRE2026_ESR_MIT.txt`). The only changes: the
GPU warm-up call in `__init__` of PDS and PKDSR is removed, and so is an unused `import tqdm` line.
