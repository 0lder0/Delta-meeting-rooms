import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

def compare_models(y_test, y_prob_emp, y_prob_rf, threshold: float = 0.50):
    def compute_metrics(y_true, y_prob):
        y_pred = (y_prob >= threshold).astype(int)
        return {
            "ROC-AUC": roc_auc_score(y_true, y_prob),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
        }

    m_emp = compute_metrics(y_test, y_prob_emp)
    m_rf = compute_metrics(y_test, y_prob_rf)
    summary = pd.DataFrame({"Empirical Baseline": m_emp, "Random Forest": m_rf})
    summary["Gain (RF-Baseline)"] = summary["Random Forest"] - summary["Empirical Baseline"]
    print(summary.round(4))

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))

    metrics = list(m_emp.keys())
    x = np.arange(len(metrics))
    w = 0.36

    b1 = ax.bar(x - w / 2, [m_emp[m] for m in metrics], w, label="Empirical Slot Baseline", color="#7F8C8D")
    b2 = ax.bar(x + w / 2, [m_rf[m] for m in metrics], w, label="Random Forest", color="#2B6CB0")

    ax.set_title(f"Test Set Performance Comparison (Threshold = {threshold:.2f})", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, rotation=15, ha="right", fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.legend(frameon=True, facecolor="white", loc="lower right", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.grid(axis="x", visible=False)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                ha="center", va="bottom", fontsize=9, color="#4A5568")
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1A365D")
    plt.tight_layout()
    plt.savefig("model_vs_baseline_bar.png", dpi=150, bbox_inches="tight")
    plt.show()
    return summary
