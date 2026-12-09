"""Load the truck toll performance index and select a representative week."""

from eathlete.filepaths_config import PROJECT_DIR

import pandas as pd

RAW_DATA_PATH = PROJECT_DIR + "/data/raw/07_Truck_Toll_Performance_Index/"


def read_in_07_truck_toll_performance_index(reference_year):
    # Index base: 2021=100
    ttp_index = pd.read_excel(RAW_DATA_PATH + "Lkw-Maut-Fahrleistungsindex-Daten.xlsx", sheet_name="Daten", skiprows=5)
    ttp_index = ttp_index.drop(columns=["Kalenderwoche", "Veränderung KSB gegenüber Vortag in Prozent",
                                        "gleitender 7-Tage-Durchschnitt KSB"])
    ttp_index = ttp_index.rename(columns={"Datum": "date", "Wochentag": "weekday", "unbereinigt": "non-adjusted",
                                          "Kalender- und saisonbereinigt (KSB)": "adjusted"})
    ttp_index = ttp_index[ttp_index["date"].dt.year == reference_year]

    weekday_translation = {
        "Montag    ": "Monday",
        "Dienstag  ": "Tuesday",
        "Mittwoch  ": "Wednesday",
        "Donnerstag": "Thursday",
        "Freitag   ": "Friday",
        "Samstag   ": "Saturday",
        "Sonntag   ": "Sunday"
    }

    ttp_index["weekday"] = ttp_index["weekday"].map(weekday_translation)

    return ttp_index


def identify_most_representative_week(reference_year):
    """
    Identify the complete Monday-Sunday week that best represents the reference year.

    The non-adjusted index has a strong weekday pattern. Therefore, each complete
    ISO week is compared against the reference year's average value per weekday,
    and the week with the lowest relative RMSE is selected. Returns the week as
    the half-open interval [start_date, end_date), with end_date on the following
    Monday.
    """
    ttp_index = read_in_07_truck_toll_performance_index(reference_year).copy()

    iso_calendar = ttp_index["date"].dt.isocalendar()
    ttp_index["iso_year"] = iso_calendar["year"].astype(int)
    ttp_index["calendar_week"] = iso_calendar["week"].astype(int)

    weekday_average = ttp_index.groupby("weekday")["non-adjusted"].mean()
    ttp_index["weekday_average"] = ttp_index["weekday"].map(weekday_average)
    ttp_index["squared_relative_deviation"] = (
        (ttp_index["non-adjusted"] - ttp_index["weekday_average"]) / ttp_index["weekday_average"]
    ) ** 2

    complete_weeks = (
        ttp_index
        .groupby(["iso_year", "calendar_week"])
        .filter(lambda week: len(week) == 7 and week["weekday"].nunique() == 7)
    )

    week_scores = (
        complete_weeks
        .groupby(["iso_year", "calendar_week"])
        .agg(
            representative_score=("squared_relative_deviation", lambda values: values.mean() ** 0.5),
            start_date=("date", "min"),
        )
        .sort_values(["representative_score", "start_date"])
    )
    most_representative_week = week_scores.index[0]
    representative_score = week_scores.iloc[0]["representative_score"]

    representative_week = complete_weeks[
        (complete_weeks["iso_year"] == most_representative_week[0])
        & (complete_weeks["calendar_week"] == most_representative_week[1])
    ].copy()

    return {
        "start_date": representative_week["date"].min().strftime("%Y-%m-%d"),
        "end_date": (
            representative_week["date"].max() + pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d"),
        "representative_score": representative_score,
    }
