"""Load Deutschlandnetz sites and grid connection capacities."""

from eathlete.filepaths_config import RAW_DATA_DIR

import pandas as pd

# The Deutschlandnetz site list uses connection capacities in 440 kVA increments.
GRID_CONNECTION_POWER_PER_CHARGING_POINT = 440


def read_in_03_deutschlandnetz():
    """Read site capacities and derive charger counts from the planned grid supply."""
    truck_mcs_network = pd.read_excel(RAW_DATA_DIR + "/03_Deutschlandnetz/Standortliste_LKW-Schnellladenetz.xlsx",
                                      skiprows=4)
    truck_mcs_network["num_charging_points"] = truck_mcs_network["Lkw-Netzanschlussleistung 2035 [kVA]"] / GRID_CONNECTION_POWER_PER_CHARGING_POINT
    truck_mcs_network[["num_charging_points", "Lkw-Netzanschlussleistung 2035 [kVA]"]] = truck_mcs_network[["num_charging_points", "Lkw-Netzanschlussleistung 2035 [kVA]"]].astype(int)
    truck_mcs_network = truck_mcs_network.drop(columns=["Bewirtschaftung",
                                                        "Bundesland",
                                                        "Netzbetreiber Nieder-/ Mittelspannung",
                                                        "Netzbetreiber Hochspannung",
                                                        "Längengrad",  # more precise data in parking location data set
                                                        "Breitengrad"])
    truck_mcs_network = truck_mcs_network.rename(
        columns={"Lkw-Netzanschlussleistung 2035 [kVA]": "grid_connection_power_kVA",
                 "ID ggü. liegender Standort (<1000 m)": "id_related_facility"})

    return truck_mcs_network
