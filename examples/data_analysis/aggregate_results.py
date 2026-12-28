# aggregating results, the input directory must have structure:
# ------ input_dir
# ---------------- model_1
# ------------------------ {lw}_{fh}_{features}
# --------------------------------- EVALUATE
# ------------------------------------------ ver_{trail_number}
# ------------------------------------------------------------- eval_results_{model_name}.json
# ---------------- model_2
# ...

import sys
import os
import json
import pandas as pd
import numpy as np
import argparse
import re
import warnings

from glob import glob


def pick_latest_trial(trials):
    """Pick a ver_N directory by its numeric trial number."""
    numbered = [(int(match.group(1)), trial) for trial in trials
                if (match := re.fullmatch(r"ver_(\d+)", os.path.basename(trial)))]
    return max(numbered)[1] if numbered else None


def check_results(result_df, expected_ids, allow_incomplete=False):
    """Require finite metrics and the expected panel membership."""
    metric_cols = result_df.columns.difference(['item_id', 'group_name'])
    if not np.isfinite(result_df[metric_cols].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite metric in results")
    actual = set(result_df['item_id'])
    expected = set(expected_ids)
    if actual != expected:
        message = f"Unexpected item_ids: missing={expected - actual}, extra={actual - expected}"
        if allow_incomplete:
            warnings.warn(message)
        else:
            raise ValueError(message)


def parse_single_results(results_path, item_csv, allow_incomplete=False):
    with open(results_path, 'r') as f:
        results_json = json.load(f)
    # flatten results json
    flatten_lst = []
    for i in results_json['final_results']:
        new_dict = {'user_id': i['user_id']}
        new_dict.update(i['metrics'])
        flatten_lst.append(new_dict)

    result_df = pd.DataFrame(flatten_lst, columns=['user_id'] + sorted({
        key for row in flatten_lst for key in row if key != 'user_id'}))
    metrics_cols = result_df.columns[~result_df.columns.isin(['user_id'])]
    mapping = item_csv.set_index('item_id')[['group_name']].to_dict()
    result_df['group_name'] = result_df['user_id'].map(mapping['group_name'])
    result_df = result_df.rename(columns={'user_id': 'item_id'})

    # # compute per df agg stats
    # mean_df = result_df.groupby(['group_name'])[metrics_cols].mean().reset_index()
    # std_df = result_df.groupby(['group_name'])[metrics_cols].std().reset_index()
    # median_df = result_df.groupby(['group_name'])[metrics_cols].median().reset_index()

    # full_results_dict = {
    #     'original': result_df,
    #     'mean': mean_df,
    #     'std': std_df,
    #     'median': median_df
    # }

    check_results(result_df, item_csv['item_id'], allow_incomplete)
    return result_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_dir",
        type=str,
        default='./outputs'
    )
    parser.add_argument(
        "--models",
        nargs='+',
        type=str,
        default=['chronos', 'tirex', 'timesfm', 'patchtst', 'dlinear', 'crossformer', 'tsmixer',
                 'itransformer', 'snaive', 'es']
    )
    parser.add_argument(
        "--fh",
        type=int,
        default=288
    )
    parser.add_argument(
        "--lw",
        type=int,
        default=1024
    )
    parser.add_argument(
        "--features",
        type=str,
        default='M'
    )
    parser.add_argument(
        "--item_csv_path",
        type=str,
        default='examples/item_csv.csv'
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default='./outputs/aggregated_results'
    )

    parser.add_argument("--allow_incomplete", action="store_true",
                        help="Warn instead of failing on unexpected item_ids")
    args = parser.parse_args()

    print(f'Aggregating results for {args.lw}_{args.fh}_{args.features}')
    print('==========================================================')
    # check if the input directory exists
    if not os.path.exists(args.results_dir):
        raise ValueError(f"Input directory {args.results_dir} does not exist")

    # get item_csv, this contains the meta information for each item id
    item_csv = pd.read_csv(args.item_csv_path)
    item_csv.index = item_csv['item_id']

    models = []
    for model in args.models:
        model_dir = os.path.join(args.results_dir, model)
        if os.path.exists(model_dir):
            models.append(model)
        else:
            print(f"Model {model} does not exist in the input directory, SKIPPING!!!!")

    results_df_lst = []
    for model in models:
        setting = f'{args.lw}_{args.fh}_{args.features}'
        pattern = os.path.join(args.results_dir, model, setting, 'EVALUATE', 'ver_*')
        trial = pick_latest_trial(glob(pattern))
        if trial:
            # get the latest trial results
            results_pattern = os.path.join(trial, f'eval_results_*.json')
            results_paths = glob(results_pattern)
            if not results_paths:
                print(f"Model {model} does not have any results in the results directory {trial}, SKIPPING!!!!")
                continue
            else:
                results_path = results_paths[0]
        else:
            results_path = None
            print(
                f"Model {model} does not have any trials starts with ver_ in the input directory {pattern}, SKIPPING!!!!")
            continue

        results_df = parse_single_results(results_path, item_csv, args.allow_incomplete)
        results_df['model'] = model
        results_df_lst.append(results_df)

    final_df = pd.concat(results_df_lst, axis=0)
    # calculate rank for each metric
    metric_names = final_df.columns[~final_df.columns.isin(['group_name', 'model', 'item_id'])]
    for metric in metric_names:
        final_df[f'{metric}_rank'] = final_df.groupby(['item_id'])[metric].rank(ascending=True)

    # Unknown items retained by --allow_incomplete have no group metadata.
    groups = final_df["group_name"]
    final_df["trend_strength"] = groups.map(lambda x: x.split("_")[0], na_action="ignore")
    final_df["seasonal_strength"] = groups.map(lambda x: x.split("_")[1], na_action="ignore")
    final_df["forecastability"] = groups.map(lambda x: x.split("_")[2], na_action="ignore")

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    final_df.to_csv(os.path.join(args.output_dir, f'results_df_{args.lw}_{args.fh}_{args.features}.csv'),
                    index=False)

    print(f'Aggregating results for {args.lw}_{args.fh}_{args.features} done. Results saved to {args.output_dir}')


if __name__ == '__main__':
    main()




