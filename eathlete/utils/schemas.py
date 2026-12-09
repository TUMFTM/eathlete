"""Define shared data records and empty table schemas."""

from dataclasses import dataclass
from datetime import datetime

import networkx as nx
import geopandas as gpd
import pandas as pd

SCENARIO_CONFIG_SCHEMA = {
    'scenario_id': str,
    'mode': str,
    'network_id': str,
    'include_transit_traffic': bool,
    'truck_battery_capacity': int,
    'reference_year': int,
    'share_hub_based': float,
    'num_autonomous_trucks': int,
    'timestep_size': int,
    'start_date': str,
    'end_date': str,
    'scenario_type': str,
    'charging_power_kw': int,
    'min_soc': float,
    'opt_chargers': float,
    'opt_vehicles': float,
}

_SCENARIO_STATS_UNIQUE = {
    'unexpected_incomplete_orders': int,
    'avg_l4_trucks_in_use': int,
    'max_num_l4_trucks_in_use': int,
    'avg_charging_delay': str,
    'avg_pickup_delay': str,
}

PROCESSING_TIME_COLUMNS = [
    'preprocessing_time_s',
    'simulation_time_s',
    'postprocessing_time_s',
    'total_processing_time_s',
]

SCENARIO_STATS_SCHEMA = {
    'scenario_id': str,
    'network_id': str,
    'include_transit_traffic': bool,
    'truck_battery_capacity': int,
    'reference_year': int,
    'share_hub_based': float,
    'num_autonomous_trucks': int,
    'scenario_type': str,
    'charging_power_kw': int,
    'min_soc': float,
    'opt_chargers': float,
    'opt_vehicles': float,
    'timestep_size': int,
    'start_date': str,
    'end_date': str,
    **_SCENARIO_STATS_UNIQUE,
    **{column: float for column in PROCESSING_TIME_COLUMNS}
}


HUB_STATS_SCHEMA = {
    'hub_id': str,
    'avg_charging_delay': float,
    'avg_pickup_delay': float,
    'regional_distance': float,
    'total_arrivals': int,
    'investment_cost': float,
    'regional_transport_cost': float
}

# Network and fleet-simulation records.
@dataclass
class LocationConfig:
    """
    Hub location configs contain just coords of the different hubs. Based on that, different network configs
    can be specified, using different charger numbers or charger power.
    """
    hlc_id: str
    location_code: str
    hub_locations: dict
    paths: dict

@dataclass
class NetworkData:
    """Network data and settings used for scenario preparation."""
    network_id: str
    nuts_version: int
    min_battery_capacity: int
    location_config: LocationConfig
    is_test_network: bool
    paths: dict
    num_plugs: dict
    num_parking_spaces: dict
    grid_connection_power: dict
    related_facilities: dict
    names: dict

@dataclass
class ScenarioData:
    """Scenario settings and derived parameters used by the simulation."""
    scenario_id: str
    mode: str
    network_id: str
    network_data: NetworkData
    reference_year: int
    include_transit_traffic: bool
    share_hub_based: float
    truck_battery_capacity: int
    charging_power: int
    start_date: datetime
    end_date: datetime
    scenario_type: str
    paths: dict
    fleet_simulation_params: dict
    opt_params: dict


# Hub-location optimization records.
@dataclass
class HLPOptData:
    """Inputs to hub-location optimization."""
    regions: list
    hub_candidates: list
    valid_col_legs: list
    valid_dist_legs: list
    valid_paths: list
    paths_by_region_pair: dict
    paths_by_col_hub: dict
    paths_by_dist_hub: dict
    demand: dict
    c_hub_construction: dict
    c_direct: dict
    c_transfer: dict
    c_collection: dict
    c_distribution: dict
    v_reachability: dict
    is_base_scn: bool


@dataclass
class HLPScenarioData:
    """Parameters defining a hub-location scenario."""
    scenario_params: dict
    hub_candidate_graph: nx.DiGraph
    nuts_gdf: gpd.GeoDataFrame
    cost_params: dict
    hub_nodes_gdf: gpd.GeoDataFrame
    transport_demand: dict
    c_hub_construction: dict
    c_direct: dict
    c_transfer: dict
    c_collection: dict
    c_distribution: dict


@dataclass
class HLPSolutionData:
    """Output data from hub-location optimization."""
    objective: float
    x: dict
    y: dict
    z: dict
    t: dict
    solver_stats: dict


@dataclass
class ScenarioEvaluationContext:
    """Bundle the scenario inputs and derived data needed for evaluation."""
    scenario_id: str
    opt_scenario: bool
    scenario_data: ScenarioData
    scaling_factor: float
    hub_stats: pd.DataFrame
    charging_points: pd.DataFrame
    active_vehicles: pd.DataFrame
    vehicles: pd.DataFrame
    vehicle_stats: pd.DataFrame
    vehicle_tracking: pd.DataFrame
    energy_provision: pd.DataFrame
    energy_storage: pd.DataFrame
    empty_legs: pd.DataFrame
    hub_order_data: pd.DataFrame
    non_hub_order_data: pd.DataFrame
    postprocessing_order_data: pd.DataFrame
    order_tracking: pd.DataFrame
    network_comparison_summary: dict
    plot_input_orders: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
