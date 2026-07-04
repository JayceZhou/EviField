# EviField

Official research code for **EviField: Uncertainty-Aware Dense Vector-Field
Prediction via Joint Evidential Covariance Modeling**.

EviField predicts a dense two-dimensional vector field together with a
per-pixel Normal-Inverse-Wishart (NIW) distribution. The output includes the
mean vector, full `2 x 2` predictive covariance, NIW evidence parameters, and
derived diagnostics such as covariance scale, anisotropy, channel coupling,
correlation, and predictive uncertainty ellipses. The same model interface is
used for optical flow and multi-focus LTEM inverse imaging.

## Code layout

| File | Purpose |
|---|---|
| `model.py` | Encoder-fusion-decoder model, NIW/NIG/Gaussian heads, task-aware optical-flow and LTEM paths |
| `evidential.py` | NIW/NIG/Gaussian parameterization, likelihoods, covariance decomposition, and risk scores |
| `loss.py` | Multi-scale vector loss, evidential likelihoods, learned readout loss, and ERA ranking loss |
| `data.py` | Optical-flow and LTEM datasets, augmentation, masking, and task-aware vector resizing |
| `config.py` | Paper training protocols and dataset locations |
| `train.py` | Deterministic, NIG, NIW, Direct-Dense NIW, Gaussian, and ERA training |
| `evaluate.py` | Optical-flow evaluation and checkpoint loading |
| `infer_ltem.py` | LTEM inference and visualization |
| `crp_formal_eval.py` | Selective-risk metrics and readout comparisons |
| `distribution_eval.py` | NLL, predictive ellipse coverage, ECE, and same-mean Gaussian comparison |
| `uncertainty_quality_eval.py` | Spearman, AUSE, risk-coverage curves, and uncertainty maps |
| `niw_tail_diagnosis.py` | NIW tail, degree-of-freedom floor, Cholesky scale, and condition diagnostics |
| `top_u_analysis.py` | High-risk/high-uncertainty pixel analysis |
| `flow_paper_visualize.py` | Optical-flow qualitative panels |
| `ltem_full_evidence.py` | LTEM accuracy, risk, covariance, and qualitative evaluation |
| `vector_cov_interpretation.py` | Full-covariance statistics and ellipse visualizations |
| `readout_generalization.py` | Sintel Clean-to-Final/KITTI readout transfer |
| `ltem_readout_generalization.py` | Scene-held-out LTEM readout transfer |
| `tools/make_shared_scale_uncertainty_visuals.py` | Shared-scale covariance decomposition panels |

Early alternative dataloaders, SEF debugging programs, learning-rate diagnosis,
checkpoint polling, and manuscript-only checkpoint-selection scripts are not
included. A small amount of zero-weight compatibility plumbing remains in the
shared training/loss classes so checkpoints produced during the final
experiments can still be loaded safely.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build appropriate for the local CUDA version when GPU
training is required.

## Data

Set the common dataset root before training or evaluation:

```bash
export EVIFIELD_DATA_ROOT=/path/to/datasets
export EVIFIELD_LTEM_ROOT=/path/to/LTEM_data
```

The optical-flow configuration expects standard dataset directories such as
`FlyingChairs_release`, `FlyingThings3D`, `Sintel`, `KITTI`, and `HD1K` below
`EVIFIELD_DATA_ROOT`. LTEM samples are discovered automatically below
`EVIFIELD_LTEM_ROOT`. Dataset files and trained checkpoints are not included.

## Smoke test

```bash
python train.py \
  --smoke-test \
  --task-type optical_flow \
  --device cpu \
  --debug-max-epochs 1 \
  --max-train-steps 1 \
  --max-val-steps 1
```

## Main training modes

Base optical-flow NIW training:

```bash
python train.py \
  --config optical_flow_standard_smix_niw_lr5e5 \
  --use-niw \
  --evidential-mode niw \
  --niw-nu-min 3.10 \
  --niw-loss-weight 1e-4 \
  --niw-loss-warmup-steps 10000 \
  --output-dir outputs/base_flow_niw
```

Component-wise NIG and Direct-Dense NIW use the same training entrypoint:

```bash
python train.py --config optical_flow_standard --use-niw --evidential-mode nig
python train.py --config optical_flow_standard --use-niw --evidential-mode mvder --flow-support-aggregation nonwarp
```

ERA refinement starts from a trained NIW checkpoint and freezes the mean
predictor:

```bash
python train.py \
  --config optical_flow_standard_smix_niw_lr5e5 \
  --resume-from checkpoints/base_flow_niw.pt \
  --start-stage S+Mix \
  --use-niw \
  --evidential-mode niw \
  --freeze-backbone \
  --freeze-mean \
  --enable-risk-alignment \
  --risk-align-score analytic_evidence \
  --risk-rank-weight 3e-4 \
  --detach-mean-for-rank \
  --debug-max-epochs 3 \
  --max-train-steps 1000 \
  --output-dir outputs/flow_era
```

Use `--config ltem --start-stage FT` for LTEM. The paper's LTEM ERA refinement
uses three epochs and 400 batches per epoch.

## Paper evaluation

Selective-risk metrics:

```bash
python crp_formal_eval.py \
  --checkpoint checkpoints/flow_era.pt \
  --output-dir outputs/flow_era_eval \
  --config optical_flow_standard_smix_niw_lr5e5 \
  --stage S+Mix \
  --task optical_flow \
  --risk-score-modes analytic_evidence
```

Distributional calibration and strict same-mean Gaussian comparison:

```bash
python distribution_eval.py \
  --run "base-niw|optical_flow|niw|optical_flow_standard_smix_niw_lr5e5|S+Mix|checkpoints/base_flow_niw.pt" \
  --run "same-mean-gaussian|optical_flow|gaussian|optical_flow_standard_smix_niw_lr5e5|S+Mix|checkpoints/flow_gaussian.pt" \
  --output-dir outputs/distribution_eval
```

Run `python SCRIPT.py --help` for the visualization, tail diagnosis, LTEM, and
readout-transfer commands listed above.

## Reproducibility scope

This directory contains the reusable source files present in the project that
map to the paper's model, training objectives, main metrics, calibration
analysis, covariance diagnostics, and readout-transfer experiments. The source
snapshot did not contain standalone reusable runners for the multi-forward
TTA/forward-backward/ensemble latency table or for the final manuscript
composition of the failure-association and triage figures. Those reported
artifacts therefore require the original intermediate evaluation outputs in
addition to this cleaned code release.
