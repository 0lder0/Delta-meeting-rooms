from rf_model import make_split, train_and_evaluate_rf
from baseline_model import run_baseline
from comparison import compare_models
from plots import rf_plot

threshold = 0.50

split = make_split("room_bookings.csv", split_mode="chronological")

rf_pipeline, y_prob_rf, y_pred_rf = train_and_evaluate_rf(split, threshold)
y_prob_emp, y_pred_emp = run_baseline(split, threshold)

X_test, y_test = split["X_test"], split["y_test"]

compare_models(y_test, y_prob_emp, y_prob_rf, threshold)
rf_plot(X_test, y_test, y_prob_rf, y_prob_emp)