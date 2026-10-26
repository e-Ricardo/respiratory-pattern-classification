# Improving Respiratory Pattern Classification Using Deep Learning

AIM 5007 — Neural Networks and Deep Learning, Final Project
**Team:** Lei Zhang, Saurabh Singh · Proposal: [docs/proposal.pdf](docs/proposal.pdf)

We extend our homework 1D CNN, which classifies respiratory signals into four patterns
(**biot, bradypnea, eupnea, kussmaul**; 200 signals × 600 samples, 50 per class), into a systematic
study of how architecture and training choices matter and whether the accuracy holds on unseen data.
The model is an experimental classifier, not a clinically validated diagnostic tool.

## Objectives

| | Objective | Where in the code |
|---|---|---|
| **O1** | Baseline: accuracy, precision, recall, macro F1, confusion matrix of the homework CNN | `respclf.models.DEFAULT`, `scripts/run_experiment.py --name baseline` |
| **O2** | Architecture effects, one change at a time: kernel size / filters, dropout, L2, pooling type, depth | `--set kernel=… filters=… dropout=… l2=… pool=… n_conv=…` |
| **O3** | Generalization: repeated stratified k-fold CV, leakage checks (duplicates, overlap) | `respclf.evaluate.cross_validate`, `scripts/audit_data.py` |
| **O4** | Error analysis of hard-to-separate classes; MLP comparison if time permits | per-fold predictions in `results/*.json`, `--set model=mlp` |

## Repository layout

```
data/raw/            breath_detection_dataset.xlsx (from Programming Assignment 2)
docs/                proposal and, later, the final report / slides
notebooks/           00_homework_baseline.ipynb (original HW2 notebook, kept unchanged) + analysis notebooks
src/respclf/
  data.py            loading, per-sample z-score, augmentation, data audit
  models.py          baseline CNN + ablation options, MLP, DEFAULT config
  evaluate.py        metrics and repeated stratified k-fold cross-validation
scripts/
  audit_data.py      Week 1 data audit  -> results/audit.json
  run_experiment.py  one configuration  -> results/<name>.json
results/             JSON output of every run (committed so both of us can compare)
figures/             plots for the report
tests/               fast checks: pytest
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Running experiments

```bash
python scripts/audit_data.py
python scripts/run_experiment.py --name baseline
python scripts/run_experiment.py --name kernel15 --set kernel=15
python scripts/run_experiment.py --name gap --set pool=gap
python scripts/run_experiment.py --name depth3_l2 --set n_conv=3 l2=1e-4 early_stopping=True
python scripts/run_experiment.py --name mlp --set model=mlp dropout=0.3
```

Every run uses 5 folds × 3 repeats by default (`--folds`, `--repeats`). With `early_stopping=True`
the validation set is carved out of the training fold, so the test fold is never used for training
or model selection. Any key of `DEFAULT` in [src/respclf/models.py](src/respclf/models.py) can be overridden.

**Audit so far:** no missing values, balanced classes, but rows **124 and 125 are exact duplicates**
(same label). They must be dropped or kept in the same fold before reporting CV results.

## Timeline

| Week | Activities | Milestone |
|---|---|---|
| 1 | Data audit; preprocessing pipeline; reproduce baseline CNN | Cleaned dataset and baseline metrics |
| 2 | Cross-validation and metrics pipeline; kernel size / filter and dropout / L2 experiments | Evaluation framework and first results |
| 3 | Pooling and depth experiments; MLP comparison (if time permits) | Complete experiment comparison table |
| 4 | Repeated-split tests of best configurations; confusion-matrix and per-class error analysis | Final results, figures and error analysis |
| 5 | Final report; presentation; clean code | Final report, code and presentation |

## Task allocation

| Member | Responsibilities |
|---|---|
| Lei Zhang | CV and evaluation pipeline; dropout, L2 and pooling experiments; MLP comparison; visualizations; report: results, limitations, conclusion |
| Saurabh Singh | Data audit and preprocessing; baseline reproduction; kernel size / filter and depth experiments; error analysis; report: introduction, dataset, methodology |
| Both | Experiment design and code review, result interpretation, presentation and submission |

## Workflow

- Work on a branch per task (`lei/dropout-l2`, `saurabh/kernel-sweep`, …) and open a pull request into
  `main`; the other member reviews before merging.
- Name result files after the experiment (`results/<name>.json`) and commit them with the code that produced them.
- Clear notebook outputs before committing unless the outputs are the deliverable.
