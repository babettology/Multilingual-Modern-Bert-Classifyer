# Informative-sentence filter for political texts (Platforms & Policies)

Research assistant project, Platforms & Policies (Gauthier, Bocconi · Le Pennec, HEC Montréal · Pons, HBS).
Author: Alice Zanni, MSc&T Data and Economics for Public Policy, École Polytechnique.

## What it does

The research project measures the policy stances politicians take in campaigns and in office, using the Manifesto Project categories. About three sentences in four carry no stance (procedure, biography, slogans, scraping noise). This project builds the first step of the pipeline, a binary classifier that flags each sentence as **informative** (a stance can be inferred) or **uninformative**.

## Repository structure

| Folder | Content |
|---|---|
| `01_slides/` | Presentation (English and French) |
| `02_annotation_R/` | R Markdown notebook for inter-annotator agreement, disagreement export and final label build |
| `03_model_python/` | mmBERT and ModernBERT classifiers, hyperparameter search, McNemar comparison (notebook, plain `.py` export, run output) |
| `04_reports/` | Annotation report, knitted R notebook, mmBERT performance report |
| `05_guidelines/` | Annotation guidelines from the research team |

## Pipeline

1. **Annotation.** Two annotators label the same 1,000 French sentences (500 professions de foi, 500 parliamentary speeches) on a 0 / 0.5 / 1 scale.
2. **Reconciliation (R).** Agreement and Cohen's kappa, export of every disagreement, joint resolution, conservative rule (remaining 0.5 becomes uninformative).
3. **Model selection (Python).** mmBERT (default settings) vs ModernBERT (16-configuration grid search) on an 800-sentence French pilot set, compared with a McNemar test.
4. **Final model.** mmBERT encoder, [CLS] vector (768) concatenated with a 4-dim one-hot source vector, linear layer 772 → 2, weighted cross-entropy, 1,990 sentences from 4 sources, stratified split on label × source.

## Key results

| | Value |
|---|---|
| Agreement, professions de foi | 86%, κ = 0.74 |
| Agreement, parliament | weak, κ ≈ 0.35 |
| Pilot, mmBERT vs ModernBERT | F1 0.84 vs 0.80, McNemar p = 0.18 |
| Final model, accuracy | 0.86 |
| Final model, macro F1 | 0.79 |
| F1 uninformative / informative | 0.91 / 0.67 (informative recall 0.60) |
| Accuracy per source | 0.84 to 0.88 |

## How to run

Python (Colab with GPU, or any CUDA machine):

```bash
pip install -r 03_model_python/requirements.txt
python 03_model_python/mmbert_vs_modernbert.py
```

The data path is set in `main_with_optimization(excel_path=...)` and points to Google Drive. Data are not included in this folder.

R: open `02_annotation_R/Annotation_phrases_francaise.Rmd` in RStudio, set `root.dir` in the setup chunk, then knit. Packages: `openxlsx`, `readr`, `dplyr`, `tidyr`, `ggplot2`, `patchwork`.

## Known limitations and planned fixes

- **Test set used during training.** `Trainer(eval_dataset=...test)` with `load_best_model_at_end=True` selects the best epoch on the held-out set, so final scores are slightly optimistic. Fix: early stopping on a separate validation split.
- **Low informative recall (0.60).** Fix: tune the decision threshold on the precision-recall curve.
- **Validation loss rises after epoch 2** while F1 still improves, a sign of overconfidence on small data. Fix: fewer epochs, label smoothing, calibration.
- **Label orientation.** In the label column `uninformative`, 1 means uninformative. The pilot script's console messages print the opposite wording, and `compute_metrics` uses `average='binary'`, so its F1 is the F1 of class 1 (uninformative). Macro F1 is the fairer headline metric.
- **R notebook, corrected.** The original version paired the two annotators' files by row position although rows were misaligned in the parliament corpus. The current version joins on the sentence text and adds a Cohen's kappa function. The original is kept in `02_annotation_R/archive/`.
- **Pilot script vs final model.** `mmbert_vs_modernbert.py` is the model selection stage (one source, `num_sources=1`). The final 4-source model with one-hot encoding and weighted loss is described in `04_reports/mmBERT_Classifier_Performance_Report.pdf`.
