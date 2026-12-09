"""Expand fleet simulation parameter sweeps and register scenarios in PostgreSQL."""

from eathlete.utils.network import validate_network_reference_year
from eathlete.utils.sql import replace_scenarios_in_db
from eathlete.fleet_simulation.params import CALIBRATION_MODE, EVALUATION_MODE, TESTING_MODE
from eathlete.fleet_simulation.params import DEFAULT_SCENARIO_SETTINGS, DEFAULT_CHARGER_REDUCTION_FACTORS
from eathlete.preprocessing.parser.parser_07_truck_toll_performance_index import identify_most_representative_week

import pandas as pd
from itertools import product


def _expand_parameter_set(variable_params: dict) -> list[dict]:
    """Expand the Cartesian product of the supplied parameter values."""
    keys = variable_params.keys()
    return [
        dict(zip(keys, values))
        for values in product(*variable_params.values())
    ]


def _scenario_id(mode: str, counter: int) -> str:
    """Format the scenario counter with the prefix and padding for its mode."""
    prefixes = {
        TESTING_MODE: "s-t",
        CALIBRATION_MODE: "s-c",
        EVALUATION_MODE: "s-",
    }
    digits = 3 if mode == EVALUATION_MODE else 2
    return f"{prefixes[mode]}{counter:0{digits}d}"


def add_scenarios_to_db(reference_year: int, network_id: str, mode: str, parameter_sets: list[dict]):
    """
    Expand the parameter grids and replace the database scenarios for one mode.

    :param reference_year: Data reference year used to select a representative simulation week. Must match the network year.
    :param network_id: ID of the network assigned to the generated scenarios.
    :param mode: Simulation mode whose scenario rows will be replaced.
    :param parameter_sets: List of parameter grids mapping override names to candidate values. Each grid expands independently.
    """
    validate_network_reference_year(network_id=network_id, reference_year=reference_year)

    week = identify_most_representative_week(reference_year)
    default_scenario = {
        **DEFAULT_SCENARIO_SETTINGS,
        "mode": mode,
        "network_id": network_id,
        "reference_year": reference_year,
        "start_date": week["start_date"],
        "end_date": week["end_date"],
    }

    scenarios = []
    for parameter_set in parameter_sets:
        for params in _expand_parameter_set(parameter_set):
            scenario_dict = {**default_scenario, **params}
            if "opt_chargers" not in params:
                scenario_dict["opt_chargers"] = DEFAULT_CHARGER_REDUCTION_FACTORS[scenario_dict["scenario_type"]]
            if scenario_dict["scenario_type"] != "hub":
                scenario_dict["share_hub_based"] = 0
            scenarios.append(scenario_dict)

    scenario_df = pd.DataFrame(scenarios).drop_duplicates().reset_index(drop=True)
    scenario_df.insert(
        0,
        "scenario_id",
        [_scenario_id(mode, counter) for counter in range(1, len(scenario_df) + 1)],
    )
    scenario_df = scenario_df[
        [
            "scenario_id",
            "mode",
            "network_id",
            "include_transit_traffic",
            "truck_battery_capacity",
            "reference_year",
            "share_hub_based",
            "num_autonomous_trucks",
            "timestep_size",
            "start_date",
            "end_date",
            "scenario_type",
            "charging_power_kw",
            "min_soc",
            "opt_chargers",
            "opt_vehicles",
        ]
    ]
    replace_scenarios_in_db(scenario_df, mode)




if __name__ == '__main__':
    ref_year = 2024
    n_id = "n-002"
    '''
    evaluation_params = {
        "truck_battery_capacity": inclusive_range(200, 1000, 200),
        "charging_power_kw": inclusive_range(200, 1000, 200),
        "scenario_type": ["hub", "autonomous", "manual"],
    }
    add_scenarios_to_db(
        reference_year=ref_year,
        network_id=n_id,
        mode=EVALUATION_MODE,
        parameter_sets=[evaluation_params],
    )
    '''

    calibration_params = {
        "min_soc": [0.8],
    }

    calibration_opt = {
        "opt_chargers": [0.4, 0.5, 0.6, 0.7, 0.8],
        "opt_vehicles": [0.5, 0.7, 0.9, 1.1, 1.3, 1.5],
    }

    calibration_non_hub = {
        "scenario_type": ["autonomous", "manual"],
        "opt_chargers": [0.4, 0.5, 0.6, 0.7, 0.8],
    }

    add_scenarios_to_db(
        reference_year=ref_year,
        network_id=n_id,
        mode=CALIBRATION_MODE,
        parameter_sets=[calibration_params, calibration_opt, calibration_non_hub],
    )
