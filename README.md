# Conformal Prediction for LLM-Based Recipe Recommendation

This repository contains the code and experiments for our paper:

> **Conformal Prediction for Statistically Reliable LLM-as-a-Judge in Recommender Systems**  
> *Submitted to CIKM 2026*

We apply conformal prediction (CP) to quantify uncertainty in LLM-based recipe recommendation. Given a user and a target recipe, an LLM predicts a rating on a 1–5 Likert scale. We extract token-level logits and use them as input to seven CP methods, producing statistically valid prediction intervals. We evaluate on the [HUMMUS](https://gitlab.com/felix134/connected-recipe-data-set/-/tree/master/data/hummus_data/preprocessed) dataset across four user groups stratified by rating variance.

---

## Repository Structure

```
.
├── data/
│   └── hummus/
│       ├── std_0_03/           # Users with rating std in [0, 0.3)
│       ├── std_03_05/          # Users with rating std in [0.3, 0.5)
│       ├── std_05_07/          # Users with rating std in [0.5, 0.7)
│       ├── std_07_inf/         # Users with rating std in [0.7, inf)
│       ├── full/               # Aggregated dataset
│       └── clean_recipes_df.csv
│
├── prompts/
│   └── hummus/
│       ├── prompt_logits_items_list.txt
│       └── prompt_logits_profiles.txt
│
├── models/                     # LLM abstraction layer
│   ├── base.py
│   ├── hf_causal.py
│   └── __init__.py
│
├── predictors/                 # CP methods
│   ├── CQR.py
│   ├── CHR.py
│   ├── R2CCP_pred.py
│   └── BoostedCP.py
│
├── LVD/                        # LVD method (run from this directory)
│   └── LVD.py
│
├── dataset_preprocessing.py    # Data cleaning and processing
├── extract_logits.py           # Extract LLM logits for cal/test sets
├── generate_profiles.py        # Generate user profiles from history
├── run_model_profile_logits.sh # Pipeline: logits + profiles for one model
├── run_cp_methods.sh           # Run all CP methods for one model
├── analyze_results.ipynb       # Aggregate and print results tables
└── requirements.txt
```

---

## Installation

We recommend using a conda environment:

```bash
conda create -n cp_recsys python=3.10
conda activate cp_recsys
pip install -r requirements.txt
```

### Additional dependencies

**CHR** requires cloning the [chr](https://github.com/msesia/chr/tree/master) repository and applying two edits to `chr/black_boxes.py`:
- `import torch.tensor as tensor` → `from torch import tensor`
- `from skgarden import RandomForestQuantileRegressor` → `from sklearn.linear_model import QuantileRegressor`

**BoostedCP** requires cloning the [boosted-conformal](https://github.com/ran-xie/boosted-conformal) repository into the project root.

**LVD** requires cloning the [LVD](https://github.com/zlin7/LVD.git) repository into the project root and installing `ipdb`.

**R2CCP** requires the R2CCP package:
```bash
pip install R2CCP-0.0.8-py3-none-any.whl --no-deps
pip install configargparse pytorch_lightning torchvision
```

---

## Data Preparation

Download the HUMMUS dataset and place it under `data/hummus/`. Each subset directory should contain:
- `cal_df.csv` — calibration pairs
- `test_df.csv` — test pairs  
- `history_df.csv` — user interaction history

---

## Running the Pipeline

### Step 1 — Extract logits and generate profiles

```bash
bash run_model_profile_logits.sh Qwen/Qwen2.5-32B-Instruct
bash run_model_profile_logits.sh meta-llama/Llama-3.1-8B-Instruct
bash run_model_profile_logits.sh mistralai/Mistral-7B-Instruct-v0.3
```

This runs three passes per model:
1. Extract logits using the items-list prompt
2. Generate user profiles from interaction history
3. Extract logits using the profile-based prompt

### Step 2 — Run CP methods

```bash
bash run_cp_methods.sh Qwen/Qwen2.5-32B-Instruct
bash run_cp_methods.sh meta-llama/Llama-3.1-8B-Instruct
bash run_cp_methods.sh mistralai/Mistral-7B-Instruct-v0.3
```

Results are saved to:
```
results/hummus/{model}/{subset}/{predictor}/{condition}/HUMMUS_{seed}.csv
```

---

## CP Methods

| Method | Description |
|---|---|
| CQR (Sym/Asym) | Conformalized Quantile Regression |
| CHR | Histogram-based quantile regression |
| R2CCP | Neural network-based CP |
| BoostedCP (LCP/CQR) | Gradient-boosted conformal prediction |
| LVD | Kernel-based local conformal prediction |

All methods use `alpha=0.10` (90% coverage target) and are evaluated over 30 random seeds.

---

## Prompting Strategies

Two prompting strategies are evaluated:

- **items-list**: the user's full interaction history (recipe features + ratings) is provided directly in the prompt
- **profile-based**: a structured user profile is generated offline from the interaction history and provided in the prompt

Results are reported for the items-list strategy; the full comparison is available in the results folder.

