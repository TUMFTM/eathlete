"""Derive truck characteristics, energy consumption, break schedules, and cost inputs."""
from eathlete.fleet_simulation.params import MANUAL_VEHICLE_COUPLING_DURATION, PICKUP_DROPOFF_DURATION, \
    AUX_LINK_TRAVEL_TIME
from eathlete.filepaths_config import CACHE
from eathlete.preprocessing.parser.parser_02_european_freight_traffic_flow_kba import get_average_load_weight
from eathlete.preprocessing.parser.parser_09_now_vehicle_data import read_in_09_now_vehicle_data
from eathlete.preprocessing.parser.parser_10_vehicle_data import sample_vehicle_energy_consumption

import math
from pathlib import Path
from joblib import Memory

cache = Memory(location=Path(CACHE, "parsed_data"), verbose=1)


@cache.cache
def get_truck_weights(reference_year):
    # Tractor and payload masses come from the source datasets.
    """
    Assemble loaded and unloaded truck masses from vehicle, trailer, and payload data.

    :param reference_year: Year used to load average payload data.
    :return: Dictionary of component and total masses in kilograms.
    """
    tractor_weight = read_in_09_now_vehicle_data()["tractor_weight"]  # [kg]
    average_payload_weight = get_average_load_weight(reference_year)
    semi_trailer_weight = 5940  # [kg]
    # source: https://www.krone-trailer.com/produkte/planen-und-pritschensattelauflieger/profi-liner
    loaded_truck_weight = tractor_weight + semi_trailer_weight + average_payload_weight
    return {
        "tractor_weight": tractor_weight,
        "average_payload_weight": average_payload_weight,
        "loaded_truck_weight": loaded_truck_weight,
    }


def get_truck_speed():
    v_avg_motorway = 70 # [km/h]  # source: Moll et al. 2020
    v_avg_off_highway = 30  # [km/h]  # source: Moll et al. 2020
    return {"v_avg_motorway": v_avg_motorway, "v_avg_off_highway": v_avg_off_highway}


def get_truck_size():
    truck_len = 16.5  # [m]
    truck_width = 2.55  # [m]
    return {"truck_len": truck_len, "truck_width": truck_width}


def calc_edge_energy_consumption(edge_len: float, elevation_difference: float, vehicle_weight: float) -> float:

    # No distance available: preserve missing consumption.
    """
    Estimate truck energy use on a road edge including elevation changes.

    :param edge_len: Edge length in metres. NaN propagates to the result.
    :param elevation_difference: Elevation change in metres, positive uphill. NaN is treated as zero.
    :param vehicle_weight: Vehicle mass in kilograms.
    :return: Net energy consumption in kWh after downhill recuperation.
    """
    if math.isnan(edge_len):
        return math.nan

    # Treat missing elevation data as flat terrain.
    if math.isnan(elevation_difference):
        elevation_difference = 0.0

    regenerative_braking_efficiency = 0.6  # FIXED, documentation in 13_ADAC_Regenerative_Braking
    powertrain_efficiency = 0.95  # battery-to-wheel efficiency, source: Tesla paper

    gravitational_acceleration = 9.81  # [m/s^2]

    # Uphill travel consumes energy. Downhill travel can recover some of it.
    potential_energy = vehicle_weight * gravitational_acceleration * elevation_difference
    potential_energy = (potential_energy / 1000) / 3600  # convert to kWh
    if elevation_difference <= 0:  # downhill
        # Apply recuperation efficiency to downhill energy recovery.
        elevation_consumption = regenerative_braking_efficiency * potential_energy
    else:  # uphill
        elevation_consumption = (1/powertrain_efficiency) * potential_energy

    # Estimate baseline energy use without elevation changes.
    specific_energy_consumption = sample_vehicle_energy_consumption(vehicle_weight)  # [kWh/km]

    edge_energy_consumption = ((0.001 * edge_len * specific_energy_consumption)  # consumption for flat terrain
                               + elevation_consumption)  # elevation component

    edge_energy_consumption = max(0, edge_energy_consumption)  # set min to 0 to avoid problems with SoCs > 1
    return edge_energy_consumption


# Manual routes alternate short and long breaks.
len_short_break = 0.75 * 3600  # [s]
len_long_break = 11 * 3600  # [s]

def get_required_total_break_time(num_breaks: int) -> float:
    """
    Sum the time required for alternating short and long breaks.

    :param num_breaks: Number of breaks, starting with a short break.
    :return: Total break time in seconds.
    """
    num_short = math.ceil(num_breaks / 2)
    num_long = num_breaks // 2

    required_break_time = (num_short * len_short_break) + (num_long * len_long_break)

    return required_break_time


def get_num_breaks(idle_time: float) -> float:

    """Count alternating breaks until they cover the specified idle time."""
    breaks_count = 0
    remaining_idle_time = idle_time

    while remaining_idle_time > 0:
        breaks_count += 1

        if breaks_count % 2 != 0:
            current_break_duration = len_short_break  # [s]
        else:
            current_break_duration = len_long_break  # [s]

        remaining_idle_time -= current_break_duration

    return breaks_count


def get_break_duration(num_breaks_before: int) -> float:
    """Return the duration of a break in the alternating break schedule."""
    if num_breaks_before % 2 == 1:
        break_time = len_long_break
    elif num_breaks_before % 2 == 0:
        break_time = len_short_break
    else:
        raise ValueError

    return break_time


def get_delay_costs(reference_year: int):

    """Return inflated cargo time and reliability costs in euros per hour."""
    # value of travel time savings (VTTS) according to de Jong 2014/values from the Netherlands 2022:
    # https://english.kimnet.nl/site/binaries/site-content/collections/documents/2024/04/03/new-values-of-travel-time-reliability-and-comfort-in-the-netherlands/Technical%252Breport%252BSignificance_%252BValues%252Bof%252BTravel%252BTime%252Bin%252Bthe%252BNetherlands%252B2022_final.pdf
    # only cargo component
    base_year = 2022  # paper is based on values from 2022
    inflation_factor = get_inflation_factor(base_year, reference_year)

    cargo_component_vot = 6.3  # [€/h], value of time (planned charging/switching stops)
    cargo_component_vor = 22.3  # [€/h], value of reliability (unplanned delays)

    cargo_component_vot = cargo_component_vot * inflation_factor
    cargo_component_vor = cargo_component_vor * inflation_factor

    vot = (cargo_component_vot * 0.8, cargo_component_vot, cargo_component_vot * 1.2)
    vor = (cargo_component_vor * 0.8, cargo_component_vor, cargo_component_vor * 1.2)

    return {"system_delay_costs": vot, "operational_delay_costs": vor}


def get_annual_mileage():
    annual_mileage = 127600  # [km/vehicle]  source: https://www.cnr.fr/en/country/germany
    return annual_mileage


def get_inflation_factor(base_year, target_year):
    """
    Calculate the price adjustment using German consumer price indices.

    :param base_year: Year of the original price.
    :param target_year: Year to express the price in.
    :return: Target-year index divided by the base-year index.
    """
    inflation_germany = {2010: 88.1,
                         # Index, source: https://genesis.destatis.de/datenbank/online/statistic/61111/table/61111-0001
                         2011: 90.0,
                         2012: 91.7,
                         2013: 93.1,
                         2014: 94.0,
                         2015: 94.5,
                         2016: 95.0,
                         2017: 96.4,
                         2018: 98.1,
                         2019: 99.5,
                         2020: 100.0,
                         2021: 103.1,
                         2022: 110.2,
                         2023: 116.7,
                         2024: 119.3,
                         2025: 121.9}
    inflation_factor = inflation_germany[target_year] / inflation_germany[base_year]
    return inflation_factor


def get_cost_params(reference_year: int) -> dict:
    # Use a fixed Milence charging price.
    """
    Build the cost assumptions for fleet evaluation.

    :param reference_year: Year used to adjust historical price inputs.
    :return: Cost assumptions with lower, central, and upper estimates, including separate delay costs.
    """
    base_year_hacker = 2023
    base_year_cnr = 2021
    hacker_inflation_factor = get_inflation_factor(base_year_hacker, reference_year)
    cnr_inflation_factor = get_inflation_factor(base_year_cnr, reference_year)

    cost_params = {  # (lb, current_param, ub)
        'automation_investment': (6_000_000_000, 6_000_000_000, 6_000_000_000),  # [EUR]
        'energy_public': (0.3, 0.399, 0.5),  # [€/kWh] source: milence, no source for variation
        'energy_private': tuple(x * hacker_inflation_factor for x in (0.15, 0.2, 0.22)), # [€/kWh]  source: Hacker et al. 2025
        'driver_salary': tuple(x * cnr_inflation_factor for x in (20, 27, 34)),  # [€/h]  # source: https://www.cnr.fr/en/detail-pays/2, no source for variation
        # truck usage: tax (0.006 €/km), maintenance (0.027 €/km), tires (0.071 €/km), insurance (0.022 €/km)
        'truck_maintenance': tuple(x * cnr_inflation_factor for x in (0.027, 0.027, 0.027)),  # [€/km]  # source: https://www.cnr.fr/en/detail-pays/2
        'truck_tires': tuple(x * cnr_inflation_factor for x in (0.0713, 0.0713, 0.0713)),  # [€/km] https://www.cnr.fr/en/detail-pays/2
        'truck_insurance': tuple(x * cnr_inflation_factor for x in (3050, 3050, 3050)),  # [€/vehicle] https://www.cnr.fr/en/detail-pays/2
        'truck_tax': tuple(x * cnr_inflation_factor for x in (929, 929, 929)),  # [€/vehicle]  https://www.cnr.fr/en/detail-pays/2
        'delay': (get_delay_costs(reference_year=reference_year)),  # [€/h]  # references see get_delay_costs
        }

    return cost_params


def get_trailer_switching_time(num_intermediate_switches: int, timestep_size: int) -> int:
    """
    Calculate the time spent handing off a trailer along a hub route.

    :param num_intermediate_switches: Number of handoffs between autonomous tractors.
    :param timestep_size: Simulation timestep in seconds.
    :return: Total seconds including the handoffs between manual and autonomous tractors at both ends and all intermediate switches.
    """
    pickup_time_mv = MANUAL_VEHICLE_COUPLING_DURATION + timestep_size
    dropoff_time_mv = MANUAL_VEHICLE_COUPLING_DURATION
    pickup_time_av = PICKUP_DROPOFF_DURATION + AUX_LINK_TRAVEL_TIME + 4 * timestep_size
    dropoff_time_av = PICKUP_DROPOFF_DURATION + AUX_LINK_TRAVEL_TIME + timestep_size

    mandatory_switching_time = (
        dropoff_time_mv
        + pickup_time_av
        + dropoff_time_av
        + pickup_time_mv
        + timestep_size
    )
    intermediate_switching_time = dropoff_time_av + pickup_time_av + timestep_size
    return mandatory_switching_time + num_intermediate_switches * intermediate_switching_time
