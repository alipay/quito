#!/usr/bin/env python3
"""
Evaluation script for time series forecasting models.

This script evaluates trained models on test data using Ray for distributed
evaluation across multiple GPUs. It uses YAML configuration files for all
evaluation parameters.

Usage:
    python quito/scripts/evaluate.py \\
        --config_path configs/evaluate/patchtst/config.yaml \\
        --num_processes 2
"""
import os
import argparse
import logging
import sys
from pathlib import Path
import torch
from omegaconf import OmegaConf, DictConfig
from torch.utils.data import DataLoader
import math
from typing import Dict, Any
import traceback
from copy import deepcopy
import time
import json
from statistics import mean

from quito.config import AutoConfig
from quito.config.training import TaskType, ModeType
from quito.metrics import _batch_metric_mean, _batch_metric_total, _batch_metric_weight
from quito.models import AutoModel
from quito.utils.distributed import setup
from quito.utils.common import set_seed
from quito.datasets import TimeSeriesDataset, load_datasets
from quito.protocol import check_benchmark_protocol

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Test time series forecasting models using YAML configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    Examples:
        """
    )

    parser.add_argument(
        "--config_path",
        type=str,
        required=True,
        help="Path to YAML config file (required)"
    )
    parser.add_argument(
        "--num_processes",
        type=int,
        required=False,
        default=1
    )
    parser.add_argument(
        "--use_gpu",
        type=int,
        default=1,
        help="Whether to use GPU (0 or 1)"
    )

    return parser.parse_args()


class ModelEvaluator:
    """
    Ray Actor for distributed model evaluation.

    Keeps model in GPU memory across multiple evaluations.
    """

    def __init__(self, model_config: DictConfig, training_config: DictConfig):
        """Initialize actor with model loaded once."""
        # Set seed
        set_seed(training_config.seed)
        # Load model once (stays in GPU memory)
        self.model = AutoModel.from_config(model_config, local_rank=-1)
        # load from checkpoint
        # setup evaluation metrics
        # Setup device
        if torch.cuda.is_available():
            self.device = 'cuda:0'
        else:
            self.device = 'cpu'

        self.model.device = self.device
        self.model = self.model.to(self.device)
        self.model.metrics = training_config.eval_metrics

        # Store config
        self.training_config = training_config
        self.batch_size = training_config.eval_batch_size

        # Tracking statistics
        self.eval_count = 0
        self.total_time = 0

    def evaluate_user(self, user_id: int, dataset: Any) -> Dict[str, float]:
        """
        Evaluate a single user's dataset.

        Args:
            user_id: User identifier

        Returns:
            Dictionary of metrics
        """
        try:
            start_time = time.time()
            if type(dataset) is TimeSeriesDataset:
                dataset = dataset.for_user(user_id)
            else:
                # Custom datasets may mutate their own buffers during selection.
                dataset = deepcopy(dataset)
                dataset.select_user_data(user_id)
            # Create dataloader
            dl = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.training_config.num_workers  # number of dataset workers
            )

            # Initialize metrics
            total_loss_dict = {}
            total_weight = {}
            n_undefined = {}
            n_samples = 0
            n_observed = 0

            # Evaluate batches
            with torch.no_grad():
                for batch_idx, batch in enumerate(dl):
                    # Evaluate step
                    loss_dict, predictions = self.model.eval_step(batch)
                    batch_size = len(predictions)
                    n_samples += batch_size
                    mask = batch.get("y_mask")
                    n_obs = int((mask[:, -predictions.shape[1]:, ...] > 0).sum().item()) if mask is not None else batch_size
                    for k in loss_dict:
                        total_weight.setdefault(k.name, 0)
                    if n_obs == 0:
                        continue
                    n_observed += n_obs

                    # Accumulate losses
                    for k, v in loss_dict.items():
                        v = v.item() if torch.is_tensor(v) else v
                        if not math.isfinite(v):
                            n_undefined[k.name] = n_undefined.get(k.name, 0) + 1
                            continue
                        weight = _batch_metric_weight(k.name, batch, predictions, n_obs)
                        v_scaled = _batch_metric_total(k.name, v, weight)
                        total_weight[k.name] += weight

                        if k.name not in total_loss_dict:
                            total_loss_dict[k.name] = v_scaled
                        else:
                            total_loss_dict[k.name] += v_scaled

            if n_observed == 0:
                raise ValueError("No observed target points")

            # Average metrics
            avg_metrics = {}
            for k, weight in total_weight.items():
                avg_metrics[k] = _batch_metric_mean(k, total_loss_dict.get(k, 0.0), weight)

            if n_undefined:
                logging.warning("User %s: undefined metric batches: %s", user_id, n_undefined)

            # Update tracking
            elapsed = time.time() - start_time
            self.eval_count += 1
            self.total_time += elapsed

            print(
                f"Evaluated user {user_id}: {avg_metrics} "
                f"(took {elapsed:.2f}s)"
            )

            return {
                "user_id": user_id,
                "metrics": avg_metrics,
                "n_samples": n_samples,
                "n_observed": n_observed,
                "n_undefined_batches": n_undefined,
                "eval_time": elapsed
            }

        except Exception as e:
            logging.error(f"Error evaluating user {user_id}: {str(e)}")
            logging.error(f"[User id {user_id}] Traceback:\n{traceback.format_exc()}")

            return {
                "user_id": user_id,
                "metrics": {},
                "n_samples": 0,
                "n_observed": 0,
                "n_undefined_batches": {},
                "error": str(e),
                "eval_time": 0
            }

    def get_stats(self) -> Dict[str, Any]:
        """Get actor statistics."""
        return {
            "eval_count": self.eval_count,
            "total_time": self.total_time,
            "avg_time_per_eval": self.total_time / self.eval_count if self.eval_count > 0 else 0
        }


class CheckpointResultsError(ValueError):
    """Invalid checkpoint results, with details for the failure report."""

    def __init__(self, failures):
        self.failures = failures
        super().__init__(str(failures))


def aggregate_checkpoint_results(results_dict, n_ckpts):
    """Validate every trace before averaging metrics over checkpoints."""
    failures = []
    aggregated = []
    for user_id, results in results_dict.items():
        def fail(index, reason):
            failures.append({"user_id": user_id, "ckpt_index": index, "reason": reason})

        if len(results) != n_ckpts:
            for index in range(len(results), n_ckpts):
                fail(index, "Missing checkpoint result")
            if len(results) > n_ckpts:
                fail(n_ckpts, "Too many checkpoint results")
        keys = set(results[0]['metrics']) if results else set()
        for index, result in enumerate(results):
            if 'error' in result:
                fail(index, result['error'])
            if result['n_samples'] <= 0:
                fail(index, "n_samples must be positive")
            metrics = result['metrics']
            if not metrics or set(metrics) != keys:
                fail(index, "Missing or inconsistent metric keys")
            for key, value in metrics.items():
                if not math.isfinite(value):
                    fail(index, f"Non-finite metric: {key}")
        if results:
            aggregated.append({
                "user_id": user_id,
                "metrics": {key: mean(r['metrics'][key] for r in results)
                            for key in keys} if not failures else {},
                "n_samples": mean(r['n_samples'] for r in results),
                "eval_time": mean(r['eval_time'] for r in results),
                "per_ckpt_metrics": [dict(r['metrics']) for r in results],
            })
    for entry in aggregated:
        results = results_dict[entry["user_id"]]
        if all("n_observed" in result for result in results):
            entry["n_observed"] = mean(result["n_observed"] for result in results)
    if failures:
        raise CheckpointResultsError(failures)
    return aggregated


def main():
    """Main testing function."""
    import ray

    args = parse_args()
    # get evaluation setup
    config, output_dir = setup(args.config_path, mode=TaskType.EVALUATE)
    # load config
    data_config, model_config, training_config = AutoConfig.from_config(config=config, rank=-1, world_size=-1,
                                                                        local_rank=-1)
    check_benchmark_protocol(data_config)
    num_workers = max(1, args.num_processes)
    if args.use_gpu:
        # initialize ray cluster for distributed training
        ray.init(num_gpus=args.num_processes)
    else:
        ray.init(num_cpus=args.num_processes)

    try:
        datasets = load_datasets(
            data_config=data_config,
            task=TaskType.EVALUATE,
            mode=ModeType.TEST,
            cleanup=False,
            concat=False,
        )
        dataset_refs = [ray.put(ds) for ds in datasets]
        if args.use_gpu:
            evaluator_cls = ray.remote(ModelEvaluator).options(num_gpus=1)
        else:
            evaluator_cls = ray.remote(ModelEvaluator).options(num_cpus=1)

        ckpts = model_config.checkpoint_path
        assert ckpts, 'One of checkpoint_path or pretrained_model_name_or_path must be provided'
        if isinstance(ckpts, str):
            ckpts = [ckpts]

        # support multiple checkpoints
        results_dict = {}
        for i, ckpt in enumerate(ckpts):
            # Create evaluator actors (one per GPU) from scratch for each ckpt
            logging.info(f"Creating {num_workers} evaluator actors for checkpoint {ckpt}")
            model_config.checkpoint_path = ckpt
            evaluators = [
                evaluator_cls.remote(model_config, training_config)
                for _ in range(num_workers)
            ]

            # Prepare evaluation tasks
            tasks = []
            for dataset_idx, dataset in enumerate(datasets):
                user_ids = sorted(dataset.get_all_ids())
                for user_id in user_ids:
                    tasks.append((dataset_idx, int(user_id)))

            logging.info(f"Total tasks to evaluate: {len(tasks)}")

            # Distribute tasks round-robin across evaluators
            futures = []
            results_metadata = {}
            for task_idx, (dataset_idx, user_id) in enumerate(tasks):
                evaluator_id = task_idx % num_workers
                evaluator = evaluators[evaluator_id]
                future = evaluator.evaluate_user.remote(user_id, dataset_refs[dataset_idx])
                futures.append(future)
                results_metadata[len(futures) - 1] = {
                    "dataset_idx": dataset_idx,
                    "user_id": user_id,
                    "evaluator_id": evaluator_id
                }

            # Collect results with progress tracking
            logging.info("Starting evaluation")
            for future_idx, future in enumerate(futures):
                try:
                    result = ray.get(future)
                except Exception as exc:
                    result = {
                        "user_id": results_metadata[future_idx]["user_id"],
                        "metrics": {}, "n_samples": 0, "eval_time": 0,
                        "error": str(exc),
                    }
                if result['user_id'] in results_dict:
                    results_dict[result['user_id']].append(result)
                else:
                    results_dict[result['user_id']] = [result]

                if (future_idx + 1) % max(1, len(futures) // 10) == 0:
                    logging.info(f"Progress: {future_idx + 1}/{len(futures)} evaluations complete")

        model_name = model_config.model_name
        try:
            results_lst = aggregate_checkpoint_results(results_dict, len(ckpts))
        except CheckpointResultsError as exc:
            with open(os.path.join(output_dir, f'eval_failures_{model_name}.json'), 'w') as f:
                json.dump(exc.failures, f)
            raise RuntimeError("Evaluation failed; see eval_failures report") from exc

        with open(os.path.join(output_dir, f'eval_results_{model_name}.json'), 'w') as f:
            final_results = {'final_results': results_lst, 'model_name': model_name}
            json.dump(final_results, f)

    finally:
        ray.shutdown()
        logging.info("Ray cluster shut down")


if __name__ == "__main__":
    main()
