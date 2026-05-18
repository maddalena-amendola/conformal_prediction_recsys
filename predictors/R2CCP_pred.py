# !wget https://files.pythonhosted.org/packages/py3/R/R2CCP/R2CCP-0.0.8-py3-none-any.whl
# !pip install R2CCP-0.0.8-py3-none-any.whl --no-deps
# !pip install configargparse pytorch_lightning torchvision

import numpy as np
import random
import torch
torch.set_float32_matmul_precision('medium')

alpha = 0.10

import json
import math
import pandas as pd
from matplotlib import pyplot as plt
import os, sys
import argparse

import os
os.makedirs('model_paths', exist_ok=True)

from R2CCP.main import R2CCP

import json
import pandas as pd
import math
from R2CCP.main import R2CCP
import numpy as np
import os
import random
import psutil
import time

from pathlib import Path

RESULTS_FOLDER = Path('../results/R2CCP/')
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

def merge_intervals(sample_intervals):
    if not sample_intervals:
        return (1,5)
    lows = [low for low, high in sample_intervals]
    highs = [high for low, high in sample_intervals]
    return (min(lows), max(highs))

def range_modification(y_qlow, y_qup, range_low,  range_up):
    y_qlow = np.clip(y_qlow, range_low, range_up)
    y_qup = np.clip(y_qup, range_low, range_up)
    return y_qlow, y_qup

def run_experiment(X_cal, y_cal, X_test, y_test, seed, RESULTS_FOLDER, dataset):
    random.seed(seed)
    np.random.seed(seed)

    X_cal  = X_cal.to_numpy().astype(np.float32)
    y_cal  = y_cal.to_numpy().astype(np.float32).ravel()
    X_test = X_test.to_numpy().astype(np.float32)
    y_test = y_test.to_numpy().astype(np.float32).ravel()
    
    if os.path.exists('model_paths/model_save_destination.pth'):
        os.remove('model_paths/model_save_destination.pth')

    model = R2CCP({'model_path': 'model_paths/model_save_destination.pth', 'max_epochs': 100, 'alpha': alpha})
    model.fit(X_cal, y_cal.flatten())
    intervals = model.get_intervals(X_test)
    intervals = [merge_intervals(sample_intervals) for sample_intervals in intervals]

    df = pd.DataFrame({
        'low':    [iv[0] for iv in intervals],
        'up':     [iv[1] for iv in intervals],
        'y_test': y_test
    })

    df.to_csv(RESULTS_FOLDER/f'{dataset}_{seed}.csv', index=False)
    
    in_interval = [
        (low <= y_true <= high)
        for (low, high), y_true in zip(intervals, y_test)
    ]
    coverage_rate  = np.mean(in_interval)
    average_width = np.mean([high - low for low, high in intervals])

    del model
    torch.cuda.empty_cache()
    time.sleep(1) 

    print(f"Seed: {seed}, Width: {average_width:.4f}, Coverage: {coverage_rate:.4f}")

    return average_width, coverage_rate

def calculate_statistics(X_cal, y_cal, X_test, y_test, RESULTS_FOLDER, num_runs=100, seed_start=1, dataset='summeval'):
    from tqdm import tqdm
    width = []
    coverage = []
    for i in tqdm(range(num_runs), desc="Running experiments"):
        seed = seed_start + i
        try:
            average_width, coverage_rate = run_experiment(X_cal, y_cal, X_test, y_test, seed, RESULTS_FOLDER, dataset)
            width.append(average_width)
            coverage.append(coverage_rate)
            print(f"Memory usage: {psutil.virtual_memory().percent}%")
        except IndexError as e:
            print(f"Skipping seed {seed} due to error: {e}")
            continue
    
    mean_width = np.mean(width)
    std_width = np.std(width)
    mean_coverage = np.mean(coverage)
    std_coverage = np.std(coverage)

    print("\nSummary of R2CCP:")
    print(f"Width: {mean_width:.4f}, {std_width:.4f}")
    print(f"Coverage: {mean_coverage:.4f}, {std_coverage:.4f}")

    return  width, coverage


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