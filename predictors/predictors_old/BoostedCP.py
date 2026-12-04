import numpy as np
import random
import torch
import os
import pandas as pd
import argparse

alpha = 0.10
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

import os, sys
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.abspath("../boosted-conformal/"))
third_party_path = os.path.abspath("../boosted-conformal/third_party")
sys.path.insert(0, third_party_path)

from boostedCP.len_local_boost import len_local_boost
from boostedCP.len_cqr_boost import len_cqr_boost

from pathlib import Path

RESULTS_FOLDER = Path('../results/BoostedCP/')
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

def range_modification(y_qlow, y_qup, range_low,  range_up):
    y_qlow = np.clip(y_qlow, range_low, range_up)
    y_qup = np.clip(y_qup, range_low, range_up)
    return y_qlow, y_qup

def run_experiment(X_cal, y_cal, X_test, y_test, seed, identifier, type = 'cqr', dataset = 'HUMMUS'):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    X_cal  = X_cal.to_numpy().astype(np.float32)
    y_cal  = y_cal.to_numpy().astype(np.float32).ravel()
    X_test = X_test.to_numpy().astype(np.float32)
    y_test = y_test.to_numpy().astype(np.float32).ravel()

    if type == 'lcp':
        results = len_local_boost(X_cal, y_cal, X_cal, y_cal,X_test, y_test, 
                                alpha, seed, n_rounds_cv=500, learning_rate=0.02, store=True, verbose=False)
    if type == 'cqr':
        results = len_cqr_boost(X_cal, y_cal, X_cal, y_cal,X_test, y_test, 
                                alpha, seed, n_rounds_cv=500, learning_rate=0.02, store=True, verbose=False)
    
    y_qlow, y_qup = range_modification(results["boosted_lower"].flatten(), results["boosted_upper"].flatten(), 1, 5)
    intervals = [
    [(low, high)] for low, high in zip(y_qlow, y_qup)
    ]

    df = pd.DataFrame({
        'low':    [iv[0][0] for iv in intervals],
        'up':     [iv[0][1] for iv in intervals],
        'y_test': y_test
    })

    df.to_csv(RESULTS_FOLDER/f'{dataset}_{identifier}_{seed}.csv', index=False)

    adjusted_intervals = [
    [
        (
            next((num for num in [1, 2, 3, 4, 5] if abs(low - num) < 0.1), low),
            next((num for num in [1, 2, 3, 4, 5] if abs(high - num) < 0.1), high)
        )
        for low, high in sample_intervals
    ]
    for sample_intervals in intervals]

    intervals = adjusted_intervals

    in_interval = [
        any(low <= true_value <= high for low, high in sample_intervals)
        for sample_intervals, true_value in zip(intervals, y_test)
    ]

    coverage_rate = np.mean(in_interval)
    average_width = np.mean([high - low for sample_intervals in intervals for low, high in sample_intervals])  

    return average_width, coverage_rate

def calculate_statistics(X_cal, y_cal, X_test, y_test, identifier, num_runs=30, seed_start=1, dataset='HUMMUS'):
    from tqdm import tqdm
    width_lcp = []
    coverage_lcp = []
    width_cqr = []
    coverage_cqr = []
    for i in tqdm(range(num_runs), desc="Running experiments"):
        seed = seed_start + i 
        average_width, coverage_rate = run_experiment(X_cal, y_cal, X_test, y_test, seed, identifier, 'lcp', dataset)
        width_lcp.append(average_width)
        coverage_lcp.append(coverage_rate)

        average_width, coverage_rate = run_experiment(X_cal, y_cal, X_test, y_test, seed, identifier, 'cqr', dataset)
        width_cqr.append(average_width)
        coverage_cqr.append(coverage_rate)

    mean_width_lcp = np.mean(width_lcp)
    std_width_lcp = np.std(width_lcp)
    mean_coverage_lcp = np.mean(coverage_lcp)
    std_coverage_lcp = np.std(coverage_lcp)
    mean_width_cqr = np.mean(width_cqr)
    std_width_cqr = np.std(width_cqr)
    mean_coverage_cqr = np.mean(coverage_cqr)
    std_coverage_cqr = np.std(coverage_cqr)
    
    print("\nSummary of Boosted LCP:")
    print(f"Width: {mean_width_lcp:.4f}, {std_width_lcp:.4f}")
    print(f"Coverage: {mean_coverage_lcp:.4f}, {std_coverage_lcp:.4f}")

    print("\nSummary of Boosted CQR:")
    print(f"Width: {mean_width_cqr:.4f}, {std_width_cqr:.4f}")
    print(f"Coverage: {mean_coverage_cqr:.4f}, {std_coverage_cqr:.4f}")
    
    return width_lcp, coverage_lcp, width_cqr, coverage_cqr



dataset = 'HUMMUS'

"""
cal_path  = "model_logits/hummus/HUMMUS_cal_logits.csv"
test_path = "model_logits/hummus/HUMMUS_test_logits.csv"
"""

parser = argparse.ArgumentParser()
parser.add_argument("--cal_path",     required=True,
                    help="Path to cal_df CSV")
parser.add_argument("--test_path",    required=True,
                    help="Path to test_df CSV")
parser.add_argument("--identifier",   
                        help="Dataset identifier for output file.")
args = parser.parse_args()

cal_df  = pd.read_csv(args.cal_path)
test_df = pd.read_csv(args.test_path)

X_cal  = cal_df.iloc[:, :-1]   # columns 0-4: logits
y_cal  = cal_df.iloc[:, -1]    # column rating
X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

width_lcp, coverage_lcp, width_cqr, coverage_cqr = calculate_statistics(X_cal, y_cal, X_test, y_test, args.identifier, 30, 1, dataset)

"""
Running experiments:   0%|                                                                                                                                                                          | 0/30 [00:00<?, ?it/s]Fitting RF model with 2000 observations...
local_cov: 0.888
local_len: 2.6645222122402776
Starting cross-validation for optimal number of boosting rounds...
Fold 0 completed.
Fold 1 completed.
Fold 2 completed.
Fold 3 completed.
Fold 4 completed.
Cross Validation completed.
Optimal boosting rounds:  499
local_cov: 0.888
local_len: 2.6645222122402776
boosted_cov: 0.8855
boosted_len: 2.5935170363351707
Fitting QR model with 2000 observations...
Fitting complete.
Making predictions using calibration data... done.
Making predictions using test data... done.
Computing score correction: -0.216
Making predictions using test data... done.
cqr_cov: 0.868
cqr_len: 2.8059258
"""