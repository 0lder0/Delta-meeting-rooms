import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def load_and_build_grid(csv_path: str = "room_bookings.csv"):
    df = pd.read_csv(csv_path, sep=";")
    df["booking_start"] = pd.to_datetime(df["booking_start"])
    df["booking_end"] = pd.to_datetime(df["booking_end"])

    start_date = pd.Timestamp("2022-02-22")
    cutoff_date = pd.to_datetime(df["when_booked"].max())
    active = df[
        (df["active"] == 1)
        & (df["booking_start"] >= start_date)
        & (df["booking_start"] < cutoff_date + pd.Timedelta(days=1))
    ].copy()

    rooms = sorted(df["name"].unique())
    room_to_idx = {r: i for i, r in enumerate(rooms)}
    dates = pd.date_range(start=start_date, end=cutoff_date, freq="D")
    slot_minutes = np.arange(7 * 60, 22 * 60, 30)  #07:00 to 21:30 (30 slots/day)
    n_dates, n_slots, n_rooms = len(dates), len(slot_minutes), len(rooms)

    # 1 = Vacant, 0 = Occupied
    is_vacant = np.ones((n_dates, n_slots, n_rooms), dtype=np.int8)
    for row in active.itertuples(index=False):
        r_idx = room_to_idx[row.name]
        cur_day = row.booking_start.normalize()
        last_day = (row.booking_end - pd.Timedelta(seconds=1)).normalize()
        while cur_day <= last_day:
            d_idx = (cur_day - start_date).days
            if 0 <= d_idx < n_dates:
                day_open = cur_day + pd.Timedelta(hours=7)
                day_close = cur_day + pd.Timedelta(hours=22)
                eff_start = max(row.booking_start, day_open)
                eff_end = min(row.booking_end, day_close)
                if eff_end > eff_start:
                    s_idx = max(0, min(n_slots, int((eff_start - day_open).total_seconds() // 1800)))
                    e_idx = max(0, min(n_slots, int(np.ceil((eff_end - day_open).total_seconds() / 1800.0))))
                    is_vacant[d_idx, s_idx:e_idx, r_idx] = 0
            cur_day += pd.Timedelta(days=1)

    d_grid, s_grid, r_grid = np.meshgrid(
        np.arange(n_dates), np.arange(n_slots), np.arange(n_rooms), indexing="ij"
    )
    flat_dates = dates[d_grid.ravel()]
    flat_slot_mins = slot_minutes[s_grid.ravel()]
    flat_rooms = np.array(rooms)[r_grid.ravel()]

    X = build_features(flat_dates, flat_slot_mins, flat_rooms, rooms)
    y = is_vacant.ravel()
    return X, y, dates, flat_dates, rooms


def build_features(dates_idx: pd.DatetimeIndex, slot_mins: np.ndarray, room_arr, room_cats: list) -> pd.DataFrame:
    tod = slot_mins / 60.0
    dow = dates_idx.dayofweek
    month = dates_idx.month
    doy = dates_idx.dayofyear
    woy = dates_idx.isocalendar().week.astype(int).values

    return pd.DataFrame({
        "room": pd.Categorical(room_arr, categories=room_cats),
        "hour": slot_mins // 60,
        "minute": slot_mins % 60,
        "time_of_day": tod,
        "day_of_week": dow,
        "is_weekend": (dow >= 5).astype(int),
        "month": month,
        "day_of_year": doy,
        "week_of_year": woy,
        "is_summer": month.isin([7, 8]).astype(int),
        "is_early_morning": (tod < 9.0).astype(int),
        "is_peak_hours": ((tod >= 10.0) & (tod < 18.0)).astype(int),
        "is_evening": (tod >= 19.0).astype(int),
        "is_winter_break": (((month == 12) & (doy >= 354)) | ((month == 1) & (doy <= 10))).astype(int),
        "sin_time": np.sin(2 * np.pi * tod / 24.0),
        "cos_time": np.cos(2 * np.pi * tod / 24.0),
        "sin_dow": np.sin(2 * np.pi * dow / 7.0),
        "cos_dow": np.cos(2 * np.pi * dow / 7.0),
        "sin_month": np.sin(2 * np.pi * month / 12.0),
        "cos_month": np.cos(2 * np.pi * month / 12.0),
    })


def build_rf_pipeline(room_cats: list, num_cols: list) -> Pipeline:
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(categories=[room_cats], handle_unknown="ignore", sparse_output=False), ["room"]),
        ("num", "passthrough", num_cols),
    ])
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=20,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def train_and_evaluate_70_30(
    csv_path: str = "room_bookings.csv",
    split_mode: str = "chronological",
    threshold: float = 0.50,
):
    X, y, dates, flat_dates, rooms = load_and_build_grid(csv_path)
    num_cols = [c for c in X.columns if c != "room"]

    if split_mode == "chronological":
        # Chronological 70/30 split
        split_date = dates[int(round(0.70 * len(dates)))]
        train_mask = flat_dates < split_date
        X_train, y_train = X.loc[train_mask], y[train_mask]
        X_test, y_test = X.loc[~train_mask], y[~train_mask]
        print(f"Chronological 70/30 Split Date: {split_date.date()}")
    elif split_mode == "random":
        # Random 70/30 split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=42
        )
    else:
        raise ValueError("split_mode should be 'chronological' or 'random'")

    print(f"Train samples: {len(X_train):,} ({len(X_train) / len(X):.2%})")
    print(f"Test samples:  {len(X_test):,} ({len(X_test) / len(X):.2%})")

    rf_pipeline = build_rf_pipeline(rooms, num_cols)
    rf_pipeline.fit(X_train, y_train)

    probs = rf_pipeline.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)

    print(f"ROC-AUC:   {roc_auc_score(y_test, probs):.4f}")
    print(f"Accuracy:  {accuracy_score(y_test, preds):.4f}")
    print(f"Precision: {precision_score(y_test, preds):.4f}")
    print(f"Recall:    {recall_score(y_test, preds):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))

    return rf_pipeline, rooms, probs


if __name__ == "__main__":
    model_pipe, room_list, y_prob_rf = train_and_evaluate_70_30("room_bookings.csv", split_mode="chronological", threshold=0.50)