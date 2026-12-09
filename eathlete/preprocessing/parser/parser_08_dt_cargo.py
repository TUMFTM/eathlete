"""Read freight departure-time distributions."""

from eathlete.filepaths_config import RAW_DATA_DIR

import pandas as pd
from pathlib import Path


def read_in_departure_distribution():
    path = Path(RAW_DATA_DIR, "08_DT_Cargo", "utilization_week.csv")
    departure_distribution = pd.read_csv(path)
    weekdays = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}
    departure_distribution["weekday"] = departure_distribution["weekday"].replace(weekdays)

    probabilities = {}
    for weekday in weekdays.values():
        weekday_view = departure_distribution[departure_distribution["weekday"] == weekday]
        probabilities[weekday] = weekday_view["avg"] / weekday_view["avg"].sum()

    departure_distribution["probability"] = pd.concat(probabilities.values())
    departure_distribution = departure_distribution.drop(columns=["avg"])

    departure_distribution_dict = {}
    for weekday in weekdays.values():
        daily_dist = departure_distribution[departure_distribution["weekday"] == weekday].drop(columns=["weekday"])
        daily_dist = daily_dist.set_index("hour").to_dict()["probability"]
        departure_distribution_dict[weekday] = daily_dist

    return departure_distribution_dict

