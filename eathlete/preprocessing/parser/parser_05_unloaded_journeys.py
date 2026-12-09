"""Parse unloaded journey counts by weight and distance band."""

from eathlete.filepaths_config import RAW_DATA_DIR

import pandas as pd
from pathlib import Path


# from data set documentation
nulagx_lower_thresholds = {1: 0, 2: 5000, 3: 10000, 4: 15000, 5: 20000, 6: 25000, 7: 30000, 8: 35000, 9: 40}
# [kg], last threshold is a proxy for infinity
distance_lower_thresholds = {1: 0, 2: 50, 3: 100, 4: 150, 5: 200, 6: 250, 7: 300, 8: 350, 9: 400, 10: 450, 11: 500}
# [km], attention, last threshold is not infinity


def read_in_05_unloaded_journeys(reference_year):
    """Return national and total empty journey counts by band for the reference year."""
    path = Path(RAW_DATA_DIR, "05_Unloaded_Journeys_KBA", f"puf_vd_1b_{reference_year}.csv")
    unloaded_journeys = pd.read_csv(path, delimiter=";")

    unloaded_journeys = unloaded_journeys[["NULAGX", "FT_ENTF21", "FT_I", "FT_G"]]

    # Represent each source band by its lower bound.
    unloaded_journeys = unloaded_journeys.replace({"NULAGX": nulagx_lower_thresholds})
    unloaded_journeys = unloaded_journeys.replace({"FT_ENTF21": distance_lower_thresholds})

    unloaded_journeys = unloaded_journeys.dropna(axis=0)

    # The source uses decimal commas for journey counts.
    unloaded_journeys["FT_G"] = unloaded_journeys["FT_G"].str.replace(',', '.')
    unloaded_journeys["FT_G"] = unloaded_journeys["FT_G"].astype(float).astype(int)
    unloaded_journeys["FT_I"] = unloaded_journeys["FT_I"].str.replace(',', '.')
    unloaded_journeys["FT_I"] = unloaded_journeys["FT_I"].astype(float).astype(int)

    unloaded_journeys = unloaded_journeys.rename({"NULAGX": "min_payload",
                                                  "FT_ENTF21": "min_distance",
                                                  "FT_G": "num_unloaded_journeys_total",
                                                  "FT_I": "num_unloaded_journeys_national",
                                                  }, axis=1)

    return unloaded_journeys


if __name__ == "__main__":
    read_in_05_unloaded_journeys(2023)
