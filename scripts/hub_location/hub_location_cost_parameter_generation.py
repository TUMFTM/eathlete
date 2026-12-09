"""Write cost parameters for hub-location scenarios."""

from eathlete.filepaths_config import HUB_LOCATION_CONFIG_DIR
import pandas as pd
import os
import json

hub_locations = pd.read_csv(os.path.join(HUB_LOCATION_CONFIG_DIR, "deutschlandnetz.csv"))

parameter_dict = {}

power_factor = 0.9  # convert apparent power to real power
parameter_dict["average_grid_connection_power"] = hub_locations["grid_connection_power [kVA]"].mean() * power_factor

parameter_dict["num_chargers"] = hub_locations["num_charging_points"].mean()
parameter_dict["num_parking_spaces"] = hub_locations["num_truck_parking_spaces"].mean()

# Convert to JSON string
json_string = json.dumps(parameter_dict)
print(json_string)