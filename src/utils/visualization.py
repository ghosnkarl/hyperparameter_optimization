import matplotlib.pyplot as plt
import pandas as pd


def plot_metrics_vs_learning_rate(
    df_metrics: pd.DataFrame,
    output_dir: str,
    filename: str,
):
    plt.figure(figsize=(10, 6))
    for metric in ["accuracy", "precision", "recall", "f1_score"]:
        plt.scatter(
            df_metrics["learning_rate"],
            df_metrics[metric],
            marker="o",
            label=metric.capitalize(),
        )

    plt.xscale("log")
    plt.xlabel("Learning Rate (log scale)")
    plt.ylabel("Metric Value")
    title = filename.replace("_", " ").title()
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{output_dir}/{filename}.png")

    print(f"Saved plot: {output_dir}/{filename}.png")
    plt.close()
