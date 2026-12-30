# QuitoBench: A High-Quality Billion-Scale CloudOps Time Series Benchmark

[![arXiv](https://img.shields.io/badge/arXiv-2603.26017-b31b1b.svg)](https://arxiv.org/abs/2603.26017)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-hq--bench%2Fquitobench-yellow)](https://huggingface.co/datasets/hq-bench/quitobench)
[![Visitors](https://visitor-badge.laobi.icu/badge?page_id=alipay.quito)](https://github.com/alipay/quito)

**QuitoBench** is a comprehensive benchmark for evaluating time series forecasting models on billion-scale CloudOps data. This repository contains the official implementation accompanying the paper:

> **QuitoBench: A High-Quality Billion-Scale CloudOps Time Series Benchmark**  
> Alipay

QuitoBench provides a unified framework that supports multiple state-of-the-art time series models including PatchTST, iTransformer, TSMixer, Crossformer, Pyraformer, and more. It offers a standardized interface for training, fine-tuning, evaluation, and hyperparameter tuning across different models and datasets.

## Table of Contents

- [About](#about)
- [Features](#features)
- [Installation](#installation)
- [The QuitoBench Dataset](#the-quitobench-dataset)
- [Quick Start](#quick-start)
- [Benchmarking Protocol](#benchmarking-protocol)
- [Supported Models](#supported-models)
- [Documentation](#documentation)
- [Citation](#citation)
- [License](#license)

## About

This repository provides:
- **Benchmark Dataset**: Access to the QuitoBench dataset with billions of CloudOps time series observations
- **Evaluation Framework**: Standardized protocols for fair comparison across models
- **Model Zoo**: Pre-configured implementations of 10+ state-of-the-art forecasting models
- **Quality Analysis Tools**: Comprehensive dataset quality assessment utilities
- **Baseline Results**: Reference performance metrics for all benchmark tasks

QuitoBench aims to advance time series forecasting research by providing a large-scale, high-quality benchmark that reflects real-world CloudOps challenges.

## Features

- **Billion-Scale Benchmark**: High-quality CloudOps time series data at unprecedented scale
- **Multiple Model Support**: PatchTST, iTransformer, TSMixer, Crossformer, Pyraformer, DLinear, TiRex, Chronos, TimesFM, Simons
- **Unified Interface**: Consistent API across all models through YAML configuration
- **Distributed Training**: Multi-GPU and multi-node support via PyTorch DistributedDataParallel
- **Hyperparameter Tuning**: Built-in Ray Tune integration for efficient parameter search
- **Dataset Quality Analysis**: Comprehensive tools for evaluating time series data quality
- **Zero-Shot Inference**: Support for pre-trained foundation models (Chronos, TimesFM, TiRex, Simons)
- **Reproducible Benchmarks**: Standardized evaluation protocols and metrics

## Installation

### Requirements

- Python >= 3.11
- PyTorch >= 2.8.0
- CUDA (for GPU support)

### Basic Installation

```bash
git clone https://github.com/alipay/quito-10b.git
cd quito-10b
pip install -r requirements.txt
```

### CLI Installation

Install QuitoBench with CLI support:

```bash
pip install -e .
```

This will install the `quito-cli` command for easy access to all training and evaluation scripts.

### Optional Dependencies

For zero-shot inference with foundation models:

```bash
# Chronos-2
pip install chronos-forecasting

# TimesFM-2.5
# Follow instructions at: https://github.com/google-research/timesfm/tree/master

# TiRex-Zero
# Follow instructions at: https://github.com/NX-AI/tirex/tree/main

# Simons
pip install "git+https://github.com/Abel-ai-lab/Simons"

# Dataset quality analysis
pip install statsmodels arch matplotlib
```
### Data Preparation

Download data from https://huggingface.co/collections/hq-bench/quitobench place the data in `examples/datasets/cluster_data`.

### Model Preparation

Prepare your Quito model checkpoints here and place them in `models/{model_name}`

## The QuitoBench Dataset

QuitoBench is a billion-scale benchmark dataset derived from real-world CloudOps operations at Alipay. The dataset features:

- **Scale**: Billions of time series observations from production systems
- **Quality**: High-quality, curated data with comprehensive quality metrics
- **Diversity**: Multiple frequency patterns (hourly, daily, etc.) and characteristics
- **Real-World**: Actual CloudOps metrics from large-scale cloud infrastructure
- **Forecasting Tasks**: Multiple prediction horizons (96, 192, 336, 720 steps)

### Dataset Quality Metrics

Each time series in QuitoBench is evaluated using:
- **Forecastability** (0-1): Measures predictability based on spectral entropy
- **Seasonality Strength** (0-1): Quantifies seasonal pattern strength
- **Stationarity**: ADF test statistics for trend analysis
- **Missing Data**: Percentage and patterns of missing values
- **Variability**: Coefficient of variation and statistical properties

See [docs/DATASET_QUALITY.md](docs/DATASET_QUALITY.md) for detailed information.

## Quick Start

### Using CLI
```bash
# Example: Evaluate Chronos on QuitoBench test data:

```bash
quito-cli evaluate --config_path configs/evaluate/chronos/config.yaml
```

**Example**: Evaluate Chronos on QuitoBench test data:

```bash
cd scripts
quito-cli evaluate --config_path ../configs/evaluate/chronos/config.yaml
```

### Using Scripts Directly

Alternatively, you can run the scripts directly from the repository root:

```bash
# Pre-training with distributed training
torchrun --nproc_per_node 4 quito/scripts/pretrain.py \
    --config_path configs/pretrain/patchtst/config.yaml --use_gpu 1

# Fine-tuning
torchrun --nproc_per_node 4 quito/scripts/finetune.py \
    --config_path configs/finetune/patchtst/config.yaml --use_gpu 1

# Evaluation
python quito/scripts/evaluate.py \
    --config_path configs/evaluate/patchtst/config.yaml \
    --num_processes 2 --use_gpu 1

# Hyperparameter tuning
python quito/scripts/tune.py \
    --config_path configs/tune/patchtst/config.yaml \
    --tuning_config_path configs/tune/patchtst/tuning_config.yaml \
    --num_processes 4 \
    --num_samples 100 \
    --use_gpu 1
```

## Configuration

All models use YAML configuration files. Example structure:

```yaml
data:
  common:
    seq_len: 512              # Input sequence length
    forecast_horizon: 96      # Prediction horizon
    features: "S"             # S: univariate, M: multivariate
    freq: "H"                 # H: hourly, D: daily, etc.

datasets:
  - dataset_name: "my_dataset"
    file_name: "datasets/parquet_data/open_hour_train/data.parquet"

model:
  model_name: "patchtst"
  # Model-specific parameters

training:
  task_type: "pretrain"       # pretrain, finetune, evaluate
  num_epochs: 10
  batch_size: 32
  learning_rate: 0.001
  device: "cuda"
  num_gpus: 1
```

Configuration files are organized in `configs/`:
- `configs/pretrain/` - Pre-training configurations (not included in this release; write your own from a `configs/finetune/` file)
- `configs/finetune/` - Fine-tuning configurations
- `configs/evaluate/` - Evaluation configurations
- `configs/tune/` - Hyperparameter tuning configurations

## Supported Models

### Trainable Models

- **PatchTST**: Patch-based transformer for long-term forecasting
- **iTransformer**: Inverted transformer architecture
- **TSMixer**: MLP-based time series model
- **Crossformer**: Cross-dimension attention for multivariate forecasting
- **Pyraformer**: Pyramidal attention mechanism
- **DLinear**: Simple linear model baseline
- **TSTrans former**: Classic transformer for time series

### Zero-Shot Inference Models

- **Chronos-2**: Amazon's pre-trained foundation model
- **TimesFM-2.5**: Google's time series foundation model
- **TiRex-Zero**: NX-AI's zero-shot forecasting model
- **Simons**: Abel AI Lab's zero-shot foundation models (25M, 60M, 178M, 297M)

Note: Zero-shot models are for inference only and cannot be fine-tuned.

## Workflow

### 1. Pre-training

Train a model from scratch on your pre-training dataset. Pre-training configs are not included in this release; create `configs/pretrain/<model>/config.yaml` from a `configs/finetune/` file and point it at your data:

```bash
quito-cli pretrain --config_path configs/pretrain/patchtst/config.yaml
```

This trains the model on unlabeled time series data to learn general patterns.

### 2. Fine-tuning

Fine-tune a pre-trained model on specific downstream tasks:

```bash
quito-cli finetune --config_path configs/finetune/patchtst/config.yaml
```

Fine-tuning uses the TRAIN portion of your TRAIN/TEST split.

### 3. Hyperparameter Tuning

Optimize hyperparameters using TRAIN/VALID split:

```bash
quito-cli tune --config_path configs/tune/patchtst/config.yaml \
              --tuning_config_path configs/tune/patchtst/tuning_config.yaml \
              --num_processes 4 \
              --num_samples 100
```

The tuning process uses Ray Tune for efficient hyperparameter search.

### 4. Evaluation

Evaluate model performance on test data:

```bash
quito-cli evaluate --config_path configs/evaluate/patchtst/config.yaml --num_processes 2 --use_gpu 1
```

Evaluation computes forecasting metrics (MSE, MAE, etc.) on the TEST set.

## Dataset Quality Analysis

QUITO includes comprehensive tools for analyzing time series dataset quality:

```bash
# Analyze individual dataset
python examples/data_analysis/analyze_dataset_quality.py

# Compare multiple datasets
python examples/data_analysis/compare_datasets_quality.py

# Analyze your own parquet files
python examples/data_analysis/analyze_open_hour_train_quality.py \
    --max_length 5000 \
    --max_series_per_file 50 \
    --sampling_strategy uniform
```

### Quality Metrics

- **Forecastability** (0-1): Predictability based on spectral entropy
- **Seasonality Strength** (0-1): Strength of seasonal patterns
- **Missing Data**: Percentage of missing values
- **Coefficient of Variation**: Relative variability
- **ADF Statistic**: Stationarity measure

See [docs/DATASET_QUALITY.md](docs/DATASET_QUALITY.md) for detailed information.

## Benchmarking Protocol

QuitoBench provides a standardized benchmarking protocol:

1. **Standardized Splits**: Pre-defined train/validation/test splits for fair comparison
2. **Multiple Horizons**: Evaluate across 96, 192, 336, and 720 step forecasts
3. **Comprehensive Metrics**: MSE, MAE, MASE, MAPE, SMAPE, and domain-specific metrics
4. **Quality Stratification**: Evaluate model performance across different data quality tiers
5. **Zero-Shot Evaluation**: Test foundation models on unseen time series

### Evaluation Metrics

QuitoBench uses the following metrics for comprehensive evaluation:
- **MSE** (Mean Squared Error): Standard squared error metric
- **MAE** (Mean Absolute Error): Absolute error metric
- **MASE** (Mean Absolute Scaled Error): Scale-independent metric
- **MAPE** (Mean Absolute Percentage Error): Percentage-based error
- **SMAPE** (Symmetric MAPE): Symmetric percentage error
- **WAPE** (Weighted Absolute Percentage Error): Add `wape` to
  `training.eval_metrics` to compute `100 * sum(abs(forecast - actual)) / sum(abs(actual))`
  over observed forecast points. A nonzero prediction during a zero-load interval
  contributes to the error. The evaluator pools the sums across batches for each
  trace, and distributed validation pools them across ranks before dividing.
  If all observed targets are zero, WAPE is undefined and the checkpoint's
  non-finite metric check rejects it.
- **MASE-Leak**: MASE with leakage considerations

## Data Format

QuitoBench expects Parquet files with the following structure:

```
Required columns:
- timestamp: Time index
- value: Time series values

Optional columns:
- item_id: For multiple series in one file
```

Example dataset structure:

```
datasets/
└── parquet_data/
    └── open_hour_train/
        ├── hour_train_hour_p1.parquet
        ├── hour_train_hour_p2.parquet
        └── ...
```

Generate sample data:

```bash
python examples/data_analysis/create_data.py
```

## Multi-GPU Training

### Single Node, Multiple GPUs

```bash
# Using torchrun (recommended)
torchrun --nproc_per_node 4 quito/scripts/pretrain.py \
    --config_path configs/pretrain/patchtst/config.yaml --use_gpu 1

# Or using quito-cli
CUDA_VISIBLE_DEVICES=0,1,2,3 quito-cli pretrain \
    --config_path configs/pretrain/patchtst/config.yaml --num_processes 4
```

### Multi-Node Training

```bash
# Node 0 (master)
torchrun --nproc_per_node 4 --nnodes 2 --node_rank 0 \
    --master_addr master_ip --master_port 29500 \
    quito/scripts/pretrain.py --config_path configs/pretrain/patchtst/config.yaml --use_gpu 1

# Node 1 (worker)
torchrun --nproc_per_node 4 --nnodes 2 --node_rank 1 \
    --master_addr master_ip --master_port 29500 \
    quito/scripts/pretrain.py --config_path configs/pretrain/patchtst/config.yaml --use_gpu 1
```

## Examples

The `examples/data_analysis/` directory contains self-contained scripts:

- `create_data.py`: Generate synthetic time series data
- `analyze_dataset_quality.py`: Analyze dataset quality metrics
- `compare_datasets_quality.py`: Compare multiple datasets
- `analyze_open_hour_train_quality.py`: Analyze your own parquet files
- `build_cluster_files.py`: Build cluster-specific datasets

See [examples/data_analysis/README.md](examples/data_analysis/README.md) for detailed information.

## Documentation

- **[pretrain.md](docs/pretrain.md)**: Pre-training guide
- **[finetune.md](docs/finetune.md)**: Fine-tuning guide
- **[evaluate.md](docs/evaluate.md)**: Evaluation guide
- **[tune.md](docs/tune.md)**: Hyperparameter tuning guide
- **[DATASET_QUALITY.md](docs/DATASET_QUALITY.md)**: Dataset quality analysis guide

## Project Structure

```
quito-10b/
├── configs/              # YAML configuration files
│   ├── pretrain/        # Pre-training configs
│   ├── finetune/        # Fine-tuning configs
│   ├── evaluate/        # Evaluation configs
│   └── tune/            # Hyperparameter tuning configs
├── docs/                # Documentation
├── examples/            # Example scripts and data analysis tools
├── quito/              # Core package
│   ├── config/         # Configuration classes
│   ├── datasets.py     # Dataset loading
│   ├── metrics.py      # Evaluation metrics
│   ├── models/         # Model implementations
│   ├── trainers/       # Training logic
│   └── utils/          # Utilities
├── scripts/            # Main training scripts
│   ├── pretrain.py    # Pre-training script
│   ├── finetune.py    # Fine-tuning script
│   ├── evaluate.py    # Evaluation script
│   └── tune.py        # Hyperparameter tuning script
├── cli.py             # Command-line interface
├── pyproject.toml     # Package configuration
└── README.md          # This file
```

## Common Use Cases

### 1. Train a Model from Scratch

```bash
# Create sample data (from repo root)
python examples/data_analysis/create_data.py

# Analyze data quality (from repo root)
python examples/data_analysis/analyze_dataset_quality.py

# Pre-train model
quito-cli pretrain --config_path configs/pretrain/patchtst/config.yaml
```

### 2. Fine-tune a Pre-trained Model

```bash
# Fine-tune on your specific task
quito-cli finetune --config_path configs/finetune/patchtst/config.yaml
```

### 3. Hyperparameter Optimization

```bash
# Tune hyperparameters
quito-cli tune --config_path configs/tune/patchtst/config.yaml \
              --tuning_config_path configs/tune/patchtst/tuning_config.yaml \
              --num_processes 4 \
              --num_samples 100
```

### 4. Zero-Shot Inference

```bash
# Evaluate pre-trained foundation model
quito-cli evaluate --config_path configs/evaluate/chronos/config.yaml
```

### 5. Batch Evaluation

```bash
# Evaluate multiple configs (from repo root using scripts directly)
for config in configs/evaluate/*/config.yaml; do
    python quito/scripts/evaluate.py --config_path $config --num_processes 2
done
```

## Troubleshooting

### Common Issues

**ModuleNotFoundError**
```bash
# Install missing dependencies
pip install -r requirements.txt
pip install -r requirements-optional.txt  # For foundation models
```

**CUDA Out of Memory**
- Reduce `batch_size` in config
- Reduce `seq_len` or `forecast_horizon`
- Use gradient accumulation
- Enable mixed precision training

**FileNotFoundError: parquet file not found**
```bash
# Generate sample data first
python examples/data_analysis/create_data.py
```

**"RuntimeError: element 0 of tensors does not require grad"**
- This occurs with zero-shot models (Chronos, TimesFM, TiRex)
- Use `evaluate` instead of `pretrain` or `finetune`

### Performance Tips

1. **Use appropriate batch size**: Start with 32 and adjust based on GPU memory
2. **Enable mixed precision**: Set `use_amp: true` in config
3. **Use multiple GPUs**: Leverage distributed training for faster training
4. **Analyze data quality first**: Use quality analysis tools before training
5. **Start with small models**: Test with DLinear or smaller models first

## Citation

If you use QuitoBench in your research, please cite:

```bibtex
@article{xue2026quitobench,
  title   = {{QuitoBench}: A High-Quality Open Time Series Forecasting Benchmark},
  author  = {Xue, Siqiao and Zhu, Zhaoyang and Zhang, Wei and
             Cai, Rongyao and Wang, Rui and
             Mu, Yixiang and Zhou, Fan and Li, Jianguo and Di, Peng and Yu, Hang},
  journal = {arXiv preprint arXiv:2603.26017},
  year    = {2026},
  url     = {https://arxiv.org/abs/2603.26017}
}
```

## License

See LICENSE file for details.

## Acknowledgments

QuitoBench is developed and maintained by the Alipay Research Team. We thank all contributors who have helped make this benchmark possible. The dataset is derived from real-world CloudOps operations at Alipay, representing years of production system experience.

## Support

For issues and questions:
- Open an issue on [GitHub Issues](https://github.com/alipay/quito-10b/issues)
- Check existing documentation in `docs/`
- Review examples in `examples/`
- Read the paper for detailed methodology and results

## Contributing

We welcome contributions to QuitoBench! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-model`)
3. Make your changes with clear commit messages
4. Add tests and documentation as needed
5. Submit a pull request

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines (if available).

---

**QuitoBench** - Advancing Time Series Forecasting Research with Billion-Scale CloudOps Data 📈

*Developed by Alipay Research Team*