import os
import random
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from mapie.regression import ConformalizedQuantileRegressor
import argparse
from pathlib import Path

def coverage_score(y_true, y_low, y_up):
    return float(((y_true >= y_low) & (y_true <= y_up)).mean())

def run_experiment(X_cal, y_cal, X_test, y_test, seed, RESULTS_FOLDER, dataset="HUMMUS"):
    random.seed(seed)
    np.random.seed(seed)

    X_cal  = X_cal.to_numpy().astype(np.float32)
    y_cal  = y_cal.to_numpy().astype(np.float32)
    X_test = X_test.to_numpy().astype(np.float32)
    y_test = y_test.to_numpy().astype(np.float32)

    X_cal_fit, X_cal_conf, y_cal_fit, y_cal_conf = train_test_split(X_cal, y_cal, test_size=0.5, random_state=seed)

    """gb_reg = GradientBoostingRegressor(
        loss="quantile", alpha=0.5, n_estimators=100, random_state=seed
    )"""
    gb_reg = GradientBoostingRegressor(loss="quantile",  n_estimators=100, max_depth=3, min_samples_leaf=20, random_state=seed)
    
    cqr = ConformalizedQuantileRegressor(estimator=gb_reg, confidence_level=0.9, prefit=False)
    cqr.fit(X_cal_fit, y_cal_fit)
    cqr.conformalize(X_cal_conf, y_cal_conf)

    # Symmetric
    _, y_pis_sym = cqr.predict_interval(X_test, symmetric_correction=True)
    y_pis_sym    = np.clip(y_pis_sym[:, :, 0], 1, 5)
    y_qlow_sym   = y_pis_sym[:, 0]
    y_qup_sym    = y_pis_sym[:, 1]
    coverage_sym = coverage_score(y_test, y_qlow_sym, y_qup_sym)
    width_sym    = (y_qup_sym - y_qlow_sym).mean()

    pd.DataFrame({
        "low":    y_qlow_sym,
        "up":     y_qup_sym,
        "y_test": y_test
    }).to_csv(RESULTS_FOLDER/f'Symmetric/{dataset}_{seed}.csv', index=False)
    
    # Asymmetric
    _, y_pis_asym = cqr.predict_interval(X_test, symmetric_correction=False)
    y_pis_asym    = np.clip(y_pis_asym[:, :, 0], 1, 5)
    y_qlow_asym   = y_pis_asym[:, 0]
    y_qup_asym    = y_pis_asym[:, 1]
    coverage_asym = coverage_score(y_test, y_qlow_asym, y_qup_asym)
    width_asym    = (y_qup_asym - y_qlow_asym).mean()

    pd.DataFrame({
        "low":    y_qlow_asym,
        "up":     y_qup_asym,
        "y_test": y_test
    }).to_csv(RESULTS_FOLDER/f'Asymmetric/{dataset}_{seed}.csv', index=False)
    
    print(f"Seed {seed} — CQR: coverage={coverage_asym:.4f}  width={width_asym:.4f}")

    return coverage_sym, width_sym, coverage_asym, width_asym


def calculate_statistics(X_cal, y_cal, X_test, y_test, RESULTS_FOLDER, num_runs=30, seed_start=1, dataset="HUMMUS"):
    from tqdm import tqdm
    coverages_sym, widths_sym = [], []
    coverages_asym, widths_asym = [], []

    for i in tqdm(range(num_runs), desc="CQR runs"):
        seed = seed_start + i
        try:
            cov_sym, wid_sym, cov_asym, wid_asym = run_experiment(
                X_cal, y_cal, X_test, y_test, seed, RESULTS_FOLDER, dataset
            )
            coverages_sym.append(cov_sym)
            widths_sym.append(wid_sym)
            coverages_asym.append(cov_asym)
            widths_asym.append(wid_asym)
        except Exception as e:
            print(f"Skipping seed {seed}: {e}")

    coverages_sym  = np.array(coverages_sym)
    widths_sym     = np.array(widths_sym)
    coverages_asym = np.array(coverages_asym)
    widths_asym    = np.array(widths_asym)

    return coverages_sym, widths_sym, coverages_asym, widths_asym


# ── Entry point ─────────────────────────────────────────────────────────────
"""
cal_path  = "model_logits/hummus/HUMMUS_cal_logits.csv"
test_path = "model_logits/hummus/HUMMUS_test_logits.csv"
"""

parser = argparse.ArgumentParser()
parser.add_argument("--cal_path",     required=True,
                    help="Path to cal_df CSV")
parser.add_argument("--test_path",    required=True,
                    help="Path to test_df CSV")
parser.add_argument("--output_path",   
                        help="Path to the output folder.")
parser.add_argument("--n_sim", default=30,   
                        help="Number of simulations.")
args = parser.parse_args()

symmetric_folder = Path(args.output_path+'/Symmetric')
symmetric_folder.mkdir(parents=True, exist_ok=True)

asymmetric_folder = Path(args.output_path+'/Asymmetric')
asymmetric_folder.mkdir(parents=True, exist_ok=True)

cal_df  = pd.read_csv(args.cal_path)
test_df = pd.read_csv(args.test_path)

X_cal  = cal_df.iloc[:, :-1]   # columns 0-4: logits
y_cal  = cal_df.iloc[:, -1]    # column rating
X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

"""print(f"Calibration : {len(cal_df)} pairs")
print(f"Test        : {len(test_df)} pairs")

print("Logit statistics:")
print(cal_df.iloc[:, :-1].describe())

print("\nCorrelation between logits:")
print(cal_df.iloc[:, :-1].corr())

print("Rating distribution:")
print(cal_df.iloc[:, -1].value_counts().sort_index())

# if you have the raw LLM scores before logit extraction
print("Softmax of mean logits (approximate rating probabilities):")
import scipy.special
mean_logits = cal_df.iloc[:, :-1].mean().values
print(scipy.special.softmax(mean_logits))"""

coverages_sym, widths_sym, coverages_asym, widths_asym = calculate_statistics(
    X_cal, y_cal, X_test, y_test, Path(args.output_path), num_runs=30, seed_start=1, dataset="HUMMUS"
)

print(f"\nSummary CQR sym ({len(coverages_sym)} runs):")
print(f"  Coverage: {coverages_sym.mean():.4f} ± {coverages_sym.std():.4f}")
print(f"  Width   : {widths_sym.mean():.4f} ± {widths_sym.std():.4f}")
# should be >= 0.90 (our alpha=0.1 target)
print(f"Fraction of runs meeting coverage >= 0.90: {(coverages_sym >= 0.90).mean():.2f}")

print(f"\nSummary CQR asym ({len(coverages_asym)} runs):")
print(f"  Coverage: {coverages_asym.mean():.4f} ± {coverages_asym.std():.4f}")
print(f"  Width   : {widths_asym.mean():.4f} ± {widths_asym.std():.4f}")
# should be >= 0.90 (our alpha=0.1 target)
print(f"Fraction of runs meeting coverage >= 0.90: {(coverages_asym >= 0.90).mean():.2f}")
