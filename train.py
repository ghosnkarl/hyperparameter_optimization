import hydra
from omegaconf import DictConfig
from itertools import product
import matplotlib as mpl
import pandas as pd

from src.utils.helpers import set_seed
from src.utils.visualization import plot_metrics_vs_learning_rate
from src.utils.training import train_and_evaluate_metrics
import torch


def apply_dlai_style():
    # Global plot style
    PLOT_STYLE = {
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "font.family": "sans",  # "sans-serif",
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "lines.linewidth": 3,
        "lines.markersize": 6,
    }

    # Custom colors (reusable)
    color_map = {
        "pink": "#F65B66",
        "blue": "#1C74EB",
        "yellow": "#FAB901",
        "red": "#DD3C66",
        "purple": "#A12F9D",
        "cyan": "#237B94",
    }
    return color_map, PLOT_STYLE


color_map, PLOT_STYLE = apply_dlai_style()
mpl.rcParams.update(PLOT_STYLE)


# Custom colors (reusable)
BLUE_COLOR_TRAIN = color_map["blue"]
PINK_COLOR_TEST = color_map["pink"]

print("✅ Custom plot style applied successfully!")


@hydra.main(version_base=None, config_path="configs", config_name="config")
def train(cfg: DictConfig):
    seed = cfg.seed
    set_seed(seed)

    output_dir = cfg.output_dir

    sweep = cfg.sweep

    dict_metrics = []

    for lr, epochs, batch_size in product(
        sweep.learning_rates, sweep.epochs, sweep.batch_sizes
    ):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        run_name = f"lr_{lr}_epochs_{epochs}_batch_size_{batch_size}"
        print(f"\n  {'=' * 50}")
        print(f"  Run: {run_name}")
        print(f"  {'=' * 50}\n")

        acc, prec, rec, f1 = train_and_evaluate_metrics(
            learning_rate=lr,
            n_epochs=epochs,
            batch_size=batch_size,
            device=device,
        )

        metrics_lr = {
            "learning_rate": lr,
            "epochs": epochs,
            "batch_size": batch_size,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
        }

        dict_metrics.append(metrics_lr)

    df_metrics = pd.DataFrame(dict_metrics)

    df_metrics.to_csv(f"{output_dir}/metrics.csv", index=False)
    plot_metrics_vs_learning_rate(df_metrics, output_dir, "metrics_vs_learning_rate")


if __name__ == "__main__":
    train()
