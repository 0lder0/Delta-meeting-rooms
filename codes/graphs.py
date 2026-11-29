import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

data = pd.read_csv("room_bookings.csv", sep=';')
data["booking_start"] = pd.to_datetime(data["booking_start"])
data["when_booked"] = pd.to_datetime(data["when_booked"])
sns.set_theme(style="whitegrid")


plt.figure(figsize=(8, 5))
sns.countplot(
    data=data, x="name", order=data["name"].value_counts().index, palette="Blues_r"
)
plt.title("Total Number of Bookings per Room", fontsize=14, fontweight="bold")
plt.xlabel("Room Letter", fontsize=12)
plt.ylabel("Booking Count", fontsize=12)
plt.tight_layout()
plt.show()

data["booking_date"] = data["booking_start"].dt.date
daily_counts = data.groupby("booking_date").size().reset_index(name="count")

plt.figure(figsize=(12, 5))
sns.lineplot(
    data=daily_counts, x="booking_date", y="count", color="teal", linewidth=1.5
)
plt.title("Room Booking Trends Over Time", fontsize=14, fontweight="bold")
plt.xlabel("Date", fontsize=12)
plt.ylabel("Number of Bookings", fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

data["day_of_week"] = data["booking_start"].dt.day_name()
data["hour"] = data["booking_start"].dt.hour

days_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

pivot_bookings = data.pivot_table(
    index="day_of_week",
    columns="hour",
    values="active",
    aggfunc="count",
    fill_value=0,
).reindex(days_order)

plt.figure(figsize=(12, 6))
sns.heatmap(pivot_bookings, cmap="YlGnBu", cbar=True, linewidths=0.5)
plt.title(
    "Booking Heatmap by Day of the Week and Hour", fontsize=14, fontweight="bold"
)
plt.xlabel("Hour of Day", fontsize=12)
plt.ylabel("Day of the Week", fontsize=12)
plt.tight_layout()
plt.show()