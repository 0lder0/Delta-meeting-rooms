import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score


def build_features(
    dates: pd.DatetimeIndex,
    slot_mins: np.ndarray,
    rooms,
    days_ahead: np.ndarray,
    room_cats: list,
) -> pd.DataFrame:
    hour = slot_mins // 60
    dow = dates.dayofweek
    df = pd.DataFrame({
        "room": pd.Categorical(rooms, categories=room_cats),
        "days_ahead": days_ahead,
        "hour": hour,
        "minute": slot_mins % 60,
        "day_of_week": dow,
        "is_weekend": (dow >= 5).astype(np.int8),
        "is_peak_hours": ((hour >= 10) & (hour < 18)).astype(np.int8),
        "month": dates.month,
        "day_of_year": dates.dayofyear,
    })
    return pd.get_dummies(df, columns=["room"], dtype=np.int8)


def load_data(csv_path: str = "room_bookings.csv"):
    df = pd.read_csv(
        csv_path,
        sep=";",
        parse_dates=["when_booked", "booking_start", "booking_end"],
    )

    start_date = pd.Timestamp("2022-02-22")
    cutoff_date = pd.Timestamp("2026-11-05")
    active = df[
        (df["active"] == 1)
        & (df["booking_start"] >= start_date)
        & (df["booking_start"] < cutoff_date + pd.Timedelta(days=1))
    ]

    rooms = sorted(df["name"].unique())
    room_to_idx = {r: i for i, r in enumerate(rooms)}
    dates = pd.date_range(start_date, cutoff_date, freq="D")
    slot_mins = np.arange(7 * 60, 22 * 60, 30)  # 07:00 to 21:30 (30 slots/day)

    # Track the earliest confirmed booking timestamp for each (day, slot, room)
    INF_TS = np.iinfo(np.int64).max
    earliest_ts = np.full((len(dates), len(slot_mins), len(rooms)), INF_TS, dtype=np.int64)

    for row in active.itertuples(index=False):
        r_idx = room_to_idx[row.name]
        wb_ts = int(row.when_booked.timestamp())
        cur_day = row.booking_start.normalize()
        last_day = (row.booking_end - pd.Timedelta(seconds=1)).normalize()

        while cur_day <= last_day:
            d_idx = (cur_day - start_date).days
            if 0 <= d_idx < len(dates):
                day_open = cur_day + pd.Timedelta(hours=7)
                day_close = cur_day + pd.Timedelta(hours=22)
                eff_start = max(row.booking_start, day_open)
                eff_end = min(row.booking_end, day_close)
                if eff_end > eff_start:
                    s_idx = int((eff_start - day_open).total_seconds() // 1800)
                    e_idx = int(np.ceil((eff_end - day_open).total_seconds() / 1800.0))
                    earliest_ts[d_idx, s_idx:e_idx, r_idx] = np.minimum(
                        earliest_ts[d_idx, s_idx:e_idx, r_idx], wb_ts
                    )
            cur_day += pd.Timedelta(days=1)

    # Flatten grid and sample 2 lead-time horizons per room-slot
    d_grid, s_grid, r_grid = np.meshgrid(
        np.arange(len(dates)), np.arange(len(slot_mins)), np.arange(len(rooms)), indexing="ij"
    )
    d_flat = np.tile(d_grid.ravel(), 2)
    s_flat = np.tile(s_grid.ravel(), 2)
    r_flat = np.tile(r_grid.ravel(), 2)

    rng = np.random.RandomState(42)
    horizons = np.array([0, 1, 2, 3, 5, 7, 10], dtype=np.int64)
    h_flat = rng.choice(horizons, size=len(d_flat))

    flat_dates = dates[d_flat]
    flat_mins = slot_mins[s_flat]
    slot_start_ts = (flat_dates + pd.to_timedelta(flat_mins, unit="m")).astype("int64") // 10**9

    # 1 = Still vacant `days_ahead` before start, 0 = Already booked
    y = (earliest_ts[d_flat, s_flat, r_flat] > (slot_start_ts - h_flat * 86400)).astype(np.int8)
    X = build_features(flat_dates, flat_mins, np.array(rooms)[r_flat], h_flat, rooms)
    return X, y, dates, flat_dates, rooms


def predict_vacant_rooms(
    target_datetime: str,
    model: RandomForestClassifier,
    room_cats: list,
    days_ahead: float | None = None,
    check_datetime: str | None = None,
    threshold: float = 0.50,
) -> pd.DataFrame:
    dt = pd.Timestamp(target_datetime)
    if days_ahead is None:
        days_ahead = (
            max(0.0, (dt - pd.Timestamp(check_datetime)).total_seconds() / 86400.0)
            if check_datetime
            else 0.0
        )

    n = len(room_cats)
    slot_min = dt.hour * 60 + (30 if dt.minute >= 30 else 0)
    q_X = build_features(
        dates=pd.DatetimeIndex([dt.normalize()] * n),
        slot_mins=np.full(n, slot_min),
        rooms=room_cats,
        days_ahead=np.full(n, days_ahead),
        room_cats=room_cats,
    )
    probs = model.predict_proba(q_X)[:, 1]

    return (
        pd.DataFrame({
            "room": room_cats,
            "days_ahead": np.round(days_ahead, 2),
            "vacancy_probability": np.round(probs, 4),
            "predicted_status": np.where(probs >= threshold, "Vacant", "Occupied"),
        })
        .sort_values("vacancy_probability", ascending=False)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    X, y, dates, flat_dates, rooms = load_data("room_bookings.csv")

    # Chronological 70% Train / 30% Test Split
    split_date = dates[int(round(0.70 * len(dates)))]
    train_mask = flat_dates < split_date

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=25,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X[train_mask], y[train_mask])

    y_pred = model.predict(X[~train_mask])
    print(f"Accuracy:  {accuracy_score(y[~train_mask], y_pred):.4f}")
    print(f"Precision: {precision_score(y[~train_mask], y_pred):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y[~train_mask], y_pred))

    # Refit on 100% of data for live predictions
    model.fit(X, y)

    print("\n=== Target: 2026-12-07 12:00 | Booking 3 days ahead ===")
    print(predict_vacant_rooms("2026-12-07 12:00:00", model, rooms, days_ahead=3).to_string(index=False))

    print("\n=== Target: 2026-12-09 12:00 | Cap resets on 2026-12-04 20:00 ===")
    print(
        predict_vacant_rooms(
            "2026-12-09 12:00:00", model, rooms, check_datetime="2026-12-04 20:00:00"
        ).to_string(index=False)
    )
