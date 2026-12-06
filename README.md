# Delta Meeting Rooms

## Authors

1. Henry Hiire
2. Jaagup Sulev
3. Lilii-Ann Older

## Motivation and goal

Meeting rooms in the Delta building are booked by students. This project examines which rooms are most used and at what times. Our goal is to train a machine learning classifier that can predict when rooms may be vacant so that students can plan their bookings ahead.

The results could help people choose rooms and times to book. UT Computer Science Institute Internal IT Support could also use the analysis to provide booking information on the deltaqr.ut.ee site.

## Dataset

The data was produced by UT Computer Science Institute Internal IT Support from bookings made through deltaqr.ut.ee. Collection started in February 2022, and the dataset contains approximately 63000 bookings until November 11, 2026.

## Who this is for

- Students booking meeting rooms, who may use the results to compare rooms and dates or times, and use the predictions to plan their bookings in advance (e.g. when they have surpassed their 4 hour booking limit for the week)
- UT Computer Science Institute Internal IT Support, which could use the analysis to share booking information with people planning ahead.

## Potential harms

People relying on the analysis could shift demand toward the days and times it recommends, changing the patterns the analysis describes. The information could also encourage people to reserve many rooms at once, reducing availability for others.

## What is in which file
- hist_model.py - code for the HistGradientBoostingClassifier model
- rf_model.py - code for the random forest model
- baseline_model.py - code for the baseline model
- comparison.py - code for comparisons between baseline and random forest model
- plots.py - code for plots from original data
- main.py - main class for running everything

Required imports:
- numpy
- matplotlib
- scikit-learn
- pandas

## How to repeat the analysis

1. Get the booking data from UT Computer Science Institute Internal IT Support.
2. Follow the steps used in this project to analyze the data.
3. Compare your results with the project's findings. Predictions are estimates, not guaranteed vacancies.
