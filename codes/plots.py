import matplotlib.pyplot as plt
import pandas as pd


def rf_plot(X_test, y_test, y_prob_rf, y_prob_emp):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.38, wspace=0.38)

    test_eval = pd.DataFrame({
        "dow": X_test["day_of_week"].values,
        "tod": X_test["time_of_day"].values,
        "actual": y_test,
        "rf_prob": y_prob_rf,
        "emp_prob": y_prob_emp,
    })

    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    hours_ticks = [0, 4, 8, 12, 16, 20, 24, 28]
    hours_labels = ["07:00", "09:00", "11:00", "13:00", "15:00", "17:00", "19:00", "21:00"]

    piv_actual = test_eval.groupby(["tod", "dow"])["actual"].mean().unstack()
    piv_rf = test_eval.groupby(["tod", "dow"])["rf_prob"].mean().unstack()

    #Actual bookings heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(piv_actual.values, aspect="auto", cmap="YlGnBu", vmin=0.2, vmax=1.0)
    ax1.set_title("Actual Vacancy Rate", fontsize=11, fontweight="bold")
    ax1.set_xticks(range(7))
    ax1.set_xticklabels(day_labels)
    ax1.set_yticks(hours_ticks)
    ax1.set_yticklabels(hours_labels)
    ax1.set_ylabel("Time of Day")
    ax1.grid(False)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="Vacancy Rate")

    #Random Forest heatmap
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(piv_rf.values, aspect="auto", cmap="YlGnBu", vmin=0.2, vmax=1.0)
    ax2.set_title("Predicted Vacancy Probability", fontsize=11, fontweight="bold")
    ax2.set_xticks(range(7))
    ax2.set_xticklabels(day_labels)
    ax2.set_yticks(hours_ticks)
    ax2.set_yticklabels(hours_labels)
    ax2.grid(False)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="Predicted Probability")
    plt.savefig("metsontubli.png", dpi=150, bbox_inches="tight")
    plt.show()
