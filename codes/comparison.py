import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _add_group_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    room_cols = [c for c in out.columns if c.startswith("room_")]
    if room_cols:
        room_matrix = out[room_cols].to_numpy()
        active_idx = room_matrix.argmax(axis=1)
        has_room = room_matrix.sum(axis=1) > 0
        room_names = [c.removeprefix("room_") for c in room_cols]
        out["room"] = np.where(
            has_room,
            [room_names[i] for i in active_idx],
            "unknown",
        )
    elif "room" not in out.columns:
        raise KeyError("Expected 'room' or 'room_*' columns in feature DataFrame.")
    else:
        out["room"] = out["room"].astype(str)

    if "time_of_day" not in out.columns:
        if {"hour", "minute"}.issubset(out.columns):
            out["time_of_day"] = (
                out["hour"].astype(int).map(lambda h: f"{h:02d}")
                + ":"
                + out["minute"].astype(int).map(lambda m: f"{m:02d}")
            )
        else:
            raise KeyError("Expected 'time_of_day' or ('hour', 'minute') in feature DataFrame.")

    return out


def compute_empirical_baseline_probs(
    X_train: pd.DataFrame,
    y_train,
    X_test: pd.DataFrame,
) -> np.ndarray:
    """Empirical slot-rate baseline grouped by room, day_of_week, and time_of_day."""
    train_df = _add_group_columns(X_train)
    test_df = _add_group_columns(X_test)
    y_train_arr = np.asarray(y_train)

    group_cols = ["room", "day_of_week", "time_of_day"]
    train_lookup = train_df[group_cols].copy()
    train_lookup["is_vacant"] = y_train_arr

    slot_probs = (
        train_lookup.groupby(group_cols, observed=False)["is_vacant"]
        .mean()
        .rename("prob_vacant")
        .reset_index()
    )

    global_mean = float(y_train_arr.mean())
    probs = (
        test_df[group_cols]
        .merge(slot_probs, on=group_cols, how="left")["prob_vacant"]
        .fillna(global_mean)
        .to_numpy()
    )
    return probs


def compare_models(
    y_test,
    y_prob_emp: np.ndarray,
    y_prob_rf: np.ndarray,
    y_prob_hgb: np.ndarray,
    threshold: float = 0.50,
    save_path: str = "model_vs_baseline_bar.png",
) -> pd.DataFrame:
    y_true = np.asarray(y_test)

    def compute_metrics(y_prob: np.ndarray) -> dict[str, float]:
        y_pred = (y_prob >= threshold).astype(int)
        return {
            "ROC-AUC": roc_auc_score(y_true, y_prob),
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
        }

    m_emp = compute_metrics(y_prob_emp)
    m_rf = compute_metrics(y_prob_rf)
    m_hgb = compute_metrics(y_prob_hgb)

    summary = pd.DataFrame({
        "Empirical Baseline": m_emp,
        "Random Forest": m_rf,
        "HistGradientBoosting": m_hgb,
    })
    summary["Best Model"] = summary[["Empirical Baseline", "Random Forest", "HistGradientBoosting"]].idxmax(axis=1)
    summary["Gain vs Baseline (Best)"] = (
        summary[["Random Forest", "HistGradientBoosting"]].max(axis=1)
        - summary["Empirical Baseline"]
    )

    print("\n=== Test Set Metric Summary ===")
    numeric_cols = ["Empirical Baseline", "Random Forest", "HistGradientBoosting", "Gain vs Baseline (Best)"]
    print_df = summary.copy()
    print_df[numeric_cols] = print_df[numeric_cols].round(4)
    print(print_df.to_string())

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.8, 5.2))

    metrics = list(m_emp.keys())
    x = np.arange(len(metrics))
    width = 0.25

    emp_vals = [m_emp[m] for m in metrics]
    rf_vals = [m_rf[m] for m in metrics]
    hgb_vals = [m_hgb[m] for m in metrics]

    bars_emp = ax.bar(
        x - width,
        emp_vals,
        width,
        label="Empirical Slot Baseline",
        color="#7F8C8D",
        edgecolor="#5A626A",
        linewidth=0.6,
    )
    bars_rf = ax.bar(
        x,
        rf_vals,
        width,
        label="Random Forest",
        color="#2B6CB0",
        edgecolor="#1E4E8C",
        linewidth=0.6,
    )
    bars_hgb = ax.bar(
        x + width,
        hgb_vals,
        width,
        label="HistGradientBoosting",
        color="#2F855A",
        edgecolor="#22543D",
        linewidth=0.6,
    )

    max_val = max(emp_vals + rf_vals + hgb_vals)
    ax.set_ylim(0, min(1.12, max(1.05, max_val + 0.09)))
    ax.set_title(
        f"Model Performance Comparison on Test Set (Threshold = {threshold:.2f})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="lower right", fontsize=9.8)

    bar_specs = [
        (bars_emp, "#4A5568", False),
        (bars_rf, "#1A365D", True),
        (bars_hgb, "#1C4532", True),
    ]
    for bars, color, is_bold in bar_specs:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold" if is_bold else "normal",
                color=color,
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    return summary

def _prepare_hgb_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str] | None]:
    """Ensure a 'room' categorical column exists if one-hot 'room_*' columns were returned."""
    if "room" in df.columns:
        out = df.copy()
        out["room"] = out["room"].astype("category")
        return out, ["room"]

    room_cols = [c for c in df.columns if c.startswith("room_")]
    if room_cols:
        out = df.drop(columns=room_cols).copy()
        room_matrix = df[room_cols].to_numpy()
        active_idx = room_matrix.argmax(axis=1)
        has_room = room_matrix.sum(axis=1) > 0
        room_names = [c.removeprefix("room_") for c in room_cols]
        room_vals = np.where(has_room, [room_names[i] for i in active_idx], "unknown")
        out["room"] = pd.Categorical(room_vals, categories=room_names + ["unknown"])
        return out, ["room"]

    return df.copy(), None


if __name__ == "__main__":
    from rf_model import load_data

    X, y, dates, flat_dates, _ = load_data("room_bookings.csv")

    split_date = dates[int(round(0.70 * len(dates)))]
    train_mask = flat_dates < split_date
    test_mask = ~train_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    y_prob_emp = compute_empirical_baseline_probs(X_train, y_train, X_test)

    # Random Forest expects numeric/one-hot columns if `room` is still categorical
    X_train_rf = pd.get_dummies(X_train, columns=["room"], dtype=np.int8) if "room" in X_train.columns else X_train
    X_test_rf = pd.get_dummies(X_test, columns=["room"], dtype=np.int8) if "room" in X_test.columns else X_test
    X_test_rf = X_test_rf.reindex(columns=X_train_rf.columns, fill_value=0)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=25,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(X_train_rf, y_train)
    y_prob_rf = rf.predict_proba(X_test_rf)[:, 1]

    X_train_hgb, cat_cols = _prepare_hgb_features(X_train)
    X_test_hgb, _ = _prepare_hgb_features(X_test)
    if cat_cols and "room" in X_test_hgb.columns:
        X_test_hgb["room"] = pd.Categorical(
            X_test_hgb["room"],
            categories=X_train_hgb["room"].cat.categories,
        )

    hgb = HistGradientBoostingClassifier(
        categorical_features=cat_cols,
        max_depth=18,
        min_samples_leaf=25,
        random_state=42,
    )
    hgb.fit(X_train_hgb, y_train)
    y_prob_hgb = hgb.predict_proba(X_test_hgb)[:, 1]

    compare_models(
        y_test=y_test,
        y_prob_emp=y_prob_emp,
        y_prob_rf=y_prob_rf,
        y_prob_hgb=y_prob_hgb,
        threshold=0.50,
        save_path="model_vs_baseline_bar.png",
    )