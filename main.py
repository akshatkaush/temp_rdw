from typing import Any, Literal

import numpy as np
import pandas as pd
import os
import multiprocessing
from tqdm import tqdm
from scipy import stats
from RDW import run_simulation
import traceback

NUM_WORKERS= 32

def run_simulation_wrapper(args_dict):
    simulation_params = args_dict.copy()
    sample_id = simulation_params.pop('sample_id', -1)
    simulation_params.pop('status', None)

    try:
        # run_simulation(**simulation_params)
        run_simulation()
        return (sample_id, 'completed')
    except Exception as e:
        print(f"ERROR in worker for Sample {sample_id}")
        traceback.print_exc()
        return (sample_id, 'failed')

if __name__ == "__main__":

    RANDOM_SEED = 42 
    np.random.seed(RANDOM_SEED)
    
    n_samples = 1
    output_dir = 'RDW_dataset'
    log_filename = 'parameter_log.csv'
    log_path = os.path.join(output_dir, log_filename)

    SELECTED_INITIAL_CONDITION = 'nucleation'
    
    ut_values = [0.745, 0.995, 1.0, 1.1]
    
    parameter_distributions = {
        'L': {'mean': 2.0 * np.pi},
        's': {'mean': 3.5},
        'h': {'mean': 1.0},
        'k': {'mean': 1.0},
        'uc': {'mean': 1.1},
        'a': {'mean': 0.3},
        'r': {'mean': 5.0},
        'epsilon': {'mean': 0.11}, 
        'nu1': {'mean': 0.0075},
        'nu2': {'mean': 0.0075}
    }

    param_columns = {}

    for param_name, mean_info in parameter_distributions.items():
        if param_name == 'L':
            continue
        mean = mean_info['mean']
        std_dev = mean / 2.0**0.5
        lower_bound, upper_bound = 0, np.inf
        a_trunc = (lower_bound - mean) / std_dev
        b_trunc = (upper_bound - mean) / std_dev
        truncnorm_dist = stats.truncnorm(a=a_trunc, b=b_trunc, loc=mean, scale=std_dev)
        param_columns[param_name] = truncnorm_dist.rvs(size=n_samples)
    
    # Set L as a constant value (not sampled from distribution)
    param_columns['L'] = 2.0 * np.pi * np.ones(n_samples)
    
    param_columns['ut'] = np.random.choice(ut_values, size=n_samples)
    param_columns['initial_condition_type'] = SELECTED_INITIAL_CONDITION
    
    param_df = pd.DataFrame(param_columns)
    param_df['sample_id'] = range(n_samples)
    param_df['output_file'] = [f'sample_{i}.mat' for i in range(n_samples)]
    param_df['status'] = 'pending'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    param_df.to_csv(log_path, index=False)

    print(f"Starting data generation for {n_samples} '{SELECTED_INITIAL_CONDITION}' samples")
    tasks = []
    for _, row in param_df.iterrows():
        args_dict = row.to_dict()
        args_dict['tfinal'] = 150
        args_dict['output_dir'] = output_dir
        args_dict['output_filename'] = args_dict.pop('output_file')
        tasks.append(args_dict)

    with multiprocessing.Pool(processes=NUM_WORKERS) as pool:
        results = list(tqdm(pool.imap(run_simulation_wrapper, tasks), total=len(tasks)))
    
    print("Data Generated")
    status_updates = {sample_id: status for sample_id, status in results}
    param_df['status'] = param_df['sample_id'].map(status_updates)
    param_df.to_csv(log_path, index=False)
    print(f"Final log and dataset saved in '{output_dir}' directory.")