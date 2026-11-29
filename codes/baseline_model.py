import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score,
    recall_score, roc_auc_score,
)


def run_baseline(split, threshold=0.50):
    X_train, y_train = split["X_train"], split["y_train"]
    X_test, y_test = split["X_test"], split["y_test"]

    group_cols = ["room", "day_of_week", "time_of_day"]
    train_lookup = X_train[group_cols].copy()
    train_lookup["is_vacant"] = y_train

    slot_probs = (
        train_lookup.groupby(group_cols, observed=False)["is_vacant"]
        .mean()
        .rename("prob_vacant")
        .reset_index()
    )

    global_mean = float(y_train.mean())
    y_prob_emp = (
        X_test[group_cols]
        .merge(slot_probs, on=group_cols, how="left")["prob_vacant"]
        .fillna(global_mean)
        .to_numpy()
    )
    y_pred_emp = (y_prob_emp >= threshold).astype(int)

    print("Empirical Slot-Rate Baseline")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob_emp):.4f}")
    print(f"Accuracy:  {accuracy_score(y_test, y_pred_emp):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred_emp):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred_emp):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_emp))

    return y_prob_emp, y_pred_emp