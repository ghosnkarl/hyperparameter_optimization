# Hyperparameter Optimization with TorchVision

A CNN trained on CIFAR-100 with learning rate grid search and evaluation across accuracy, precision, recall, and F1 score. Includes both an interactive notebook and a configurable training script powered by Hydra.

## Project Structure

```
.
├── configs/config.yaml          # Sweep configuration (learning rates, epochs, batch sizes)
├── src/
│   ├── models/simpleCNN.py      # SimpleCNN architecture
│   └── utils/
│       ├── helpers.py           # Seed utility
│       ├── training.py          # Training and evaluation logic
│       ├── visualization.py     # Plotting functions
│       └── progressbar.py       # Nested tqdm progress bars
├── train.py                     # Hydra-powered training script with grid sweep
├── tuning_and_metrics.ipynb     # Interactive notebook for exploration
├── outputs/                     # Generated CSVs and plots
└── requirements.txt
```

## Installation

**Requirements:** Python 3.10+, CUDA-capable GPU recommended.

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies (CUDA 12.8)
pip install -r requirements.txt
```

> For CPU-only, remove the `--extra-index-url` line from `requirements.txt` before installing.

## Usage

### Training Script (grid sweep)

Runs a full grid search over all combinations of learning rates, epochs, and batch sizes defined in `configs/config.yaml`. Results are saved to `outputs/`.

```bash
python train.py
```

**Override config values from the command line:**

```bash
python train.py sweep.learning_rates=[0.001,0.01] sweep.epochs=[25] sweep.batch_sizes=[128]
```

### Notebook

Open `tuning_and_metrics.ipynb` in Jupyter to interactively explore learning rate effects and visualize metrics.

```bash
jupyter notebook tuning_and_metrics.ipynb
```

## Configuration

Edit `configs/config.yaml` to change sweep parameters:

```yaml
sweep:
  learning_rates: [0.00001, 0.0001, 0.001, 0.01, 0.1]
  epochs: [20]
  batch_sizes: [64]

seed: 42
output_dir: outputs/
```

## Outputs

After a training run, `outputs/` will contain:
- `metrics.csv` — per-run results (accuracy, precision, recall, F1)
- `metrics_vs_learning_rate.png` — plot of all metrics across learning rates
