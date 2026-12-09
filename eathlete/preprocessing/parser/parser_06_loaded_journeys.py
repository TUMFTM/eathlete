"""Parse loaded journey counts by payload and distance band."""

from eathlete.filepaths_config import RAW_DATA_DIR

import pandas as pd
from pathlib import Path


# from data set documentation
nulagx_lower_thresholds = {1: 0, 2: 5000, 3: 10000, 4: 15000, 5: 20000, 6: 25000, 7: 30000, 8: 35000, 9: 40}
# [kg], last threshold is a proxy for infinity
distance_lower_thresholds = {1: 0, 2: 50, 3: 100, 4: 150, 5: 200, 6: 250, 7: 300, 8: 350, 9: 400, 10: 450, 11: 500,
                             12: 550, 13: 600, 14: 650, 15: 700, 16: 750, 17: 800, 18: 850, 19: 900, 20: 950,
                             21: 1000}
# [km], attention, last threshold is  proxy for infinity


def read_in_06_loaded_journeys(reference_year):
    """Return national and total loaded journey counts by band for the reference year."""
    path = Path(RAW_DATA_DIR, "06_Loaded_Journeys_KBA", f"puf_vd_1a_{reference_year}.csv")
    loaded_journeys = pd.read_csv(path, delimiter=";")

    loaded_journeys = loaded_journeys[["NULAGX", "FT_ENTF21", "FT_I", "FT_G"]]

    # Represent each source band by its lower bound.
    loaded_journeys = loaded_journeys.replace({"NULAGX": nulagx_lower_thresholds})
    loaded_journeys = loaded_journeys.replace({"FT_ENTF21": distance_lower_thresholds})

    loaded_journeys = loaded_journeys.dropna(axis=0)

    # The source uses decimal commas for journey counts.
    loaded_journeys["FT_G"] = loaded_journeys["FT_G"].str.replace(',', '.')
    loaded_journeys["FT_G"] = loaded_journeys["FT_G"].astype(float).astype(int)
    loaded_journeys["FT_I"] = loaded_journeys["FT_I"].str.replace(',', '.')
    loaded_journeys["FT_I"] = loaded_journeys["FT_I"].astype(float).astype(int)

    loaded_journeys = loaded_journeys.rename({"NULAGX": "min_payload",
                                              "FT_ENTF21": "min_distance",
                                              "FT_G": "num_loaded_journeys_total",
                                              "FT_I": "num_loaded_journeys_national",
                                              }, axis=1)

    return loaded_journeys


if __name__ == "__main__":
    read_in_06_loaded_journeys(2023)
