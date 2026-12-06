import pandas as pd
import matplotlib.pyplot as plt

def plot_vacancy_heatmaps(
    X_test: pd.DataFrame,
    y_test,
    y_prob,
    lead_days: int = 0,
    save_path: str = "vacancy_heatmaps.pdf",
):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(wspace=0.28)

    # Filter to a single lead-time horizon so busy hours aren't washed out by 10-day-ahead slots
    mask = X_test["days_ahead"].values == lead_days
    X_sub = X_test.loc[mask]
    tod = X_sub["hour"].values + X_sub["minute"].values / 60.0

    test_eval = pd.DataFrame({
        "dow": X_sub["day_of_week"].values,
        "tod": tod,
        "actual": y_test[mask],
        "pred_prob": y_prob[mask],
    })

    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    hours_ticks = [0, 4, 8, 12, 16, 20, 24, 28]
    hours_labels = ["07:00", "09:00", "11:00", "13:00", "15:00", "17:00", "19:00", "21:00"]

    piv_actual = test_eval.groupby(["tod", "dow"])["actual"].mean().unstack()
    piv_pred = test_eval.groupby(["tod", "dow"])["pred_prob"].mean().unstack()

    # Left: Actual historical vacancy rate
    im1 = ax1.imshow(piv_actual.values, aspect="auto", cmap="YlGnBu", vmin=0.2, vmax=1.0)
    ax1.set_title(f"Actual Vacancy Rate (0d ahead)", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xticks(range(7))
    ax1.set_xticklabels(day_labels, fontsize=11)
    ax1.set_yticks(hours_ticks)
    ax1.set_yticklabels(hours_labels, fontsize=11)
    ax1.set_ylabel("Time of Day", fontsize=12, fontweight="bold")
    ax1.grid(False)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label("Vacancy Rate", fontsize=11)
    cbar1.ax.tick_params(labelsize=10)

    # Right: Model predicted vacancy probability
    im2 = ax2.imshow(piv_pred.values, aspect="auto", cmap="YlGnBu", vmin=0.2, vmax=1.0)
    ax2.set_title(f"Predicted Vacancy Probability (0d ahead)", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xticks(range(7))
    ax2.set_xticklabels(day_labels, fontsize=11)
    ax2.set_yticks(hours_ticks)
    ax2.set_yticklabels(hours_labels, fontsize=11)
    ax2.grid(False)
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label("Predicted Probability", fontsize=11)
    cbar2.ax.tick_params(labelsize=10)

    plt.savefig(save_path, bbox_inches="tight")
    plt.show()