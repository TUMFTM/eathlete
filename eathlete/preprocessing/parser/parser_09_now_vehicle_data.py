"""Load NOW vehicle data and fill missing battery capacities."""

from eathlete.filepaths_config import RAW_DATA_DIR

import pandas as pd
from pathlib import Path


def read_in_09_now_vehicle_data():
    """Return average truck parameters after filling missing usable battery capacities."""
    path = Path(RAW_DATA_DIR, "09_NOW_Klimafreundliche_Nutzfahrzeuge", "truck_data.xlsx")
    vehicle_data = pd.read_excel(path, sheet_name="data", skiprows=1)
    vehicle_data = vehicle_data.drop(vehicle_data.columns[0], axis=1)
    # Estimate the usable share from vehicles that report both capacities.
    calc_base = vehicle_data.copy().dropna(subset=["gross battery capacity [kWh]", "net battery capacity [kWh]"])
    calc_base["gross net ratio"] = (calc_base["net battery capacity [kWh]"] /
                                    calc_base["gross battery capacity [kWh]"])

    average_share_usable_capacity = calc_base["gross net ratio"].mean()
    vehicle_data["net battery capacity [kWh]"] = vehicle_data["net battery capacity [kWh]"].fillna(
        vehicle_data["gross battery capacity [kWh]"] * average_share_usable_capacity)

    vehicle_data["range loaded [km]"] = (vehicle_data["net battery capacity [kWh]"] / vehicle_data[
        "energy consumption loaded [kWh/100 km]"]) * 100
    vehicle_data["range unloaded [km]"] = (vehicle_data["net battery capacity [kWh]"] / vehicle_data[
        "energy consumption unloaded [kWh/100 km]"]) * 100

    return_values = {
        "tractor_weight": vehicle_data["weight tractor unit [kg]"].mean(),
        "truck_energy_consumption_loaded": vehicle_data["energy consumption loaded [kWh/100 km]"].mean() / 100,
        "truck_energy_consumption_unloaded": vehicle_data["energy consumption unloaded [kWh/100 km]"].mean() / 100,
        "truck_range_loaded": vehicle_data["range loaded [km]"].mean(),
        "truck_range_unloaded": vehicle_data["range unloaded [km]"].mean(),
        "truck_charging_power": vehicle_data["net battery capacity [kWh]"].mean(),
        "truck_battery_capacity": vehicle_data["max charging power dc [kW]"].mean()}

    return return_values


if __name__ == "__main__":
    read_in_09_now_vehicle_data()
