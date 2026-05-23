# !git clone https://github.com/zlin7/LVD.git
# %cd LVD
# !pip install ipdb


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

import json
import pandas as pd
import math
from data.preprocess_small_datasets import pretrain_general
from models.regmodel import KernelMLKR
from models.conformal import LocalConditional, PIConstructor
import numpy as np
import os
import random
import psutil
import time
import argparse

from pathlib import Path

RESULTS_FOLDER = Path('../results/LVD/')
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

def range_modification(y_qlow, y_qup, range_low,  range_up):
    y_qlow = np.clip(y_qlow, range_low, range_up)
    y_qup = np.clip(y_qup, range_low, range_up)
    return y_qlow, y_qup

def run_experiment(X_cal, y_cal, X_test, y_test, seed, RESULTS_FOLDER, dataset):
    random.seed(seed)
    np.random.seed(seed)

    X_cal  = X_cal.to_numpy().astype(np.float32)
    y_cal  = y_cal.to_numpy().astype(np.float32)
    X_test = X_test.to_numpy().astype(np.float32)
    y_test = y_test.to_numpy().astype(np.float32)
    
    y_cal = y_cal.reshape(-1, 1)
    y_test = y_test.reshape(-1, 1)

    DNN_model, readout_layer = pretrain_general(X_cal, y_cal, seed=seed, quiet=True, model_setting=0)
    embed_cal = DNN_model.embed(X_cal)
    embed_test = DNN_model.embed(X_test)

    kernel_model = KernelMLKR(d=10, seed=seed, n_iters=500, norm=True, lr=1e-3)
    kernel_model.fit(embed_cal, y_cal.flatten()) 

    lvd = LocalConditional(K_obj=kernel_model)
    lvd.fit(embed_cal, y_cal.flatten(), m=readout_layer)

    results = lvd.eval(embed_test, y_test.flatten(), lvd.PI, alpha=alpha, quiet=False)

    y_qlow = results['lo'].to_numpy()
    y_qup = results['hi'].to_numpy()
    y_qlow, y_qup = range_modification(y_qlow, y_qup, 1, 5)

    intervals = [[(low, high)] for low, high in zip(y_qlow, y_qup)]
    #print(intervals)
    
    df = pd.DataFrame({
        'low':    [iv[0][0] for iv in intervals],
        'up':     [iv[0][1] for iv in intervals],
        'y_test': y_test.flatten()
    })
    
    df.to_csv(RESULTS_FOLDER/f'{dataset}_{seed}.csv', index=False)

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

    print(f"Seed: {seed}, Width: {average_width:.4f}, Coverage: {coverage_rate:.4f}")

    return average_width, coverage_rate

def calculate_statistics(X_cal, y_cal, X_test, y_test, RESULTS_FOLDER, num_runs=100, seed_start=1, dataset = 'HUMMUS'):
    from tqdm import tqdm
    width = []
    coverage = []
    for i in tqdm(range(num_runs), desc="Running experiments"):
        seed = seed_start + i
        try:
            average_width, coverage_rate = run_experiment(X_cal, y_cal, X_test, y_test, seed, RESULTS_FOLDER, dataset)
            width.append(average_width)
            coverage.append(coverage_rate)
        except IndexError as e:
            print(f"Skipping seed {seed} due to error: {e}")
            continue
    
    mean_width = np.mean(width)
    std_width = np.std(width)
    mean_coverage = np.mean(coverage)
    std_coverage = np.std(coverage)

    print("\nSummary of LVD:")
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