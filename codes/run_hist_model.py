from hist_model import load_data, predict_vacant_rooms
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score
from plots import plot_vacancy_heatmaps

X, y, dates, flat_dates, rooms = load_data("room_bookings.csv")

# Chronological 70% Train / 30% Test Split
split_date = dates[int(round(0.70 * len(dates)))]
train_mask = flat_dates < split_date

model = HistGradientBoostingClassifier(
    categorical_features=["room"],
    max_depth=18,
    min_samples_leaf=25,
    random_state=42,
)
model.fit(X[train_mask], y[train_mask])

test_mask = ~train_mask
y_pred = model.predict(X[test_mask])
y_prob_rf = model.predict_proba(X[test_mask])[:, 1]

plot_vacancy_heatmaps(
    X_test=X[test_mask],
    y_test=y[test_mask],
    y_prob=y_prob_rf,
    lead_days=0,
    save_path="vacancy_heatmaps.png",
)

y_pred = model.predict(X[~train_mask])
print(f"Accuracy:  {accuracy_score(y[~train_mask], y_pred):.4f}")
print(f"Precision: {precision_score(y[~train_mask], y_pred):.4f}")
print("Confusion Matrix:\n", confusion_matrix(y[~train_mask], y_pred))

# Refit on 100% of data for live predictions
model.fit(X, y)

print("\nTarget: 2026-12-07 12:00 | Booking 3 days ahead")
print(predict_vacant_rooms("2026-12-07 12:00:00", model, rooms, days_ahead=3).to_string(index=False))

print("\nTarget: 2026-12-09 12:00 | Cap resets on 2026-12-04 20:00")
print(
    predict_vacant_rooms(
        "2026-12-09 12:00:00", model, rooms, check_datetime="2026-12-04 20:00:00"
    ).to_string(index=False)
)
