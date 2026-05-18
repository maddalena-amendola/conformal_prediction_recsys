# !git clone https://github.com/msesia/chr.git
# %cd chr
# !pip install rpy2
# %load_ext autoreload
# %autoreload 2
# %matplotlib inline
# %config InlineBackend.figure_format = 'svg'

# There are two edits in the chr/black_boxes.py, otherwise the code will not run.
#Edit the black_boxes.py: 'import torch.tensor as tensor' → 'from torch import tensor'
#Edit the black_boxes.py: 'from skgarden import RandomForestQuantileRegressor' → 'from sklearn.linear_model import QuantileRegressor'

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os
import sys
import pdb
import torch
from tqdm import tqdm

alpha = 0.10
print("Is CUDA available? {}".format(torch.cuda.is_available()))

from tqdm.autonotebook import tqdm
from sklearn.model_selection import train_test_split

sys.path.insert(0, '..')

import json
import pandas as pd
import math
import numpy as np
import os
import random
import argparse

from chr.black_boxes import QNet
from chr.histogram import Histogram
from chr.grey_boxes import HistogramAccumulator

from pathlib import Path

def range_modification(y_qlow, y_qup, range_low,  range_up):
    y_qlow = np.clip(y_qlow, range_low, range_up)
    y_qup = np.clip(y_qup, range_low, range_up)
    return y_qlow, y_qup

def run_experiment(X_cal, y_cal, X_test, y_test, seed, RESULTS_FOLDER, dataset='HUMMUS'):
    random.seed(seed)
    np.random.seed(seed)

    X_cal  = X_cal.to_numpy().astype(np.float32)
    y_cal  = y_cal.to_numpy().astype(np.float32)
    X_test = X_test.to_numpy().astype(np.float32)
    y_test = y_test.to_numpy().astype(np.float32)

    grid_quantiles = np.arange(0.01, 1.0, 0.01)

    bbox = QNet(
        grid_quantiles,
        X_cal.shape[1],
        no_crossing=True,
        batch_size=32,
        dropout=0.1,
        num_epochs=1000,
        learning_rate=0.0005,
        num_hidden=256,
        calibrate=False
    )

    bbox.fit(X_cal, y_cal)

    grid_histogram = np.arange(0, 6, 0.1)

    hist = Histogram(grid_quantiles, grid_histogram)

    Q_test = bbox.predict(X_test)

    histogram_test = hist.compute_histogram(Q_test, 0, 6, 0.001)

    accumulator = HistogramAccumulator(histogram_test, grid_histogram, alpha=alpha, delta_alpha=0.01)

    epsilon = np.random.uniform(low=0.0, high=1.0, size=X_test.shape[0])
    S, bands = accumulator.predict_intervals(alpha, epsilon=epsilon)
    S_int = [np.arange(S[i][0],S[i][1]+1) for i in range(len(S))]
    intervals_crch = np.array([[grid_histogram[S_int[i]-1][0],grid_histogram[S_int[i]][-1]] for i in range(len(S_int))])

    y_qlow = np.min(intervals_crch, axis=1)
    y_qup = np.max(intervals_crch, axis=1)

    y_qlow, y_qup = range_modification(y_qlow, y_qup, 1, 5)
    intervals = [
    [(low, high)] for low, high in zip(y_qlow, y_qup)
]

    df = pd.DataFrame({
        'low':    [iv[0][0] for iv in intervals],
        'up':     [iv[0][1] for iv in intervals],
        'y_test': y_test
    })

    df.to_csv(RESULTS_FOLDER/f'{dataset}_{seed}.csv', index=False)

    adjusted_intervals = [
    [
        (
            next((num for num in [1, 2, 30, 4, 5] if abs(low - num) < 0.1), low),
            next((num for num in [1, 2, 30, 4, 5] if abs(high - num) < 0.1), high)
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

def calculate_statistics(X_cal, y_cal, X_test, y_test, RESULTS_FOLDER, num_runs=100, seed_start=1, dataset='HUMMUS'):
    
    width = []
    coverage = []
    for i in tqdm(range(num_runs), desc="Running experiments"):
        seed = seed_start + i
        average_width, coverage_rate = run_experiment(X_cal, y_cal, X_test, y_test, seed, RESULTS_FOLDER, dataset)
        width.append(average_width)
        coverage.append(coverage_rate)

    mean_width = np.mean(width)
    std_width = np.std(width)
    mean_coverage = np.mean(coverage)
    std_coverage = np.std(coverage)

    print("\nSummary of CHR:")
    print(f"Width: {mean_width:.4f}, {std_width:.4f}")
    print(f"Coverage: {mean_coverage:.4f}, {std_coverage:.4f}")

    return  width, coverage

dataset = 'HUMMUS'
"""
cal_path  = "../model_logits/hummus/HUMMUS_cal_logits.csv"
test_path = "../model_logits/hummus/HUMMUS_test_logits.csv"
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

RESULTS_FOLDER = Path(args.output_path)
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

cal_df  = pd.read_csv(args.cal_path)
test_df = pd.read_csv(args.test_path)

X_cal  = cal_df.iloc[:, :-1]   # columns 0-4: logits
y_cal  = cal_df.iloc[:, -1]    # column rating
X_test = test_df.iloc[:, :-1]
y_test = test_df.iloc[:, -1]

width, coverage = calculate_statistics(X_cal, y_cal, X_test, y_test, RESULTS_FOLDER, int(args.n_sim), 1, dataset)

"""
Summary of CHR:
Width: 2.0649, 0.0353
Coverage: 0.8875, 0.0034
"""