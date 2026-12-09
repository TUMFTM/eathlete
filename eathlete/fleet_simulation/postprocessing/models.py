from eathlete.utils.access import get_osmnx_graph

import pandas as pd
from pathlib import Path
from dataclasses import dataclass


class RawScenarioStats:
    """Mutable state accumulated while reading scenario events."""
    def __init__(self, scenario_data):
        self.scenario_data = scenario_data
        self.scenario_id = scenario_data.scenario_id
        self.network_id = scenario_data.network_id

        hub_graph = get_osmnx_graph(scenario_data.network_data.paths["hub_network"])
        self.edge_dict = {edge_id: data for _, _, edge_id, data in hub_graph.edges(data=True, keys=True)}
        hub_ids = [data['hub_id'] for node, data in hub_graph.nodes(data=True) if 'hub_id' in data]
        vehicles_df = pd.read_parquet(Path(scenario_data.paths["input"], 'vehicles.parquet'))
        vehicle_ids = vehicles_df['vehicle_id'].tolist()

        # Stats
        # Contain tuples (queue_time, delay)
        self.hub_charging_delays = {hub_id: [] for hub_id in hub_ids}
        self.hub_pickup_delay = {hub_id: [] for hub_id in hub_ids}

        # Contains tuples (time, energy_provided)
        self.hub_energy_provision = {hub_id: [] for hub_id in hub_ids}
        self.hub_energy_storage = {hub_id: [] for hub_id in hub_ids}

        # Contain tuples (timestamp, -1 if truck left else 1)
        self.hub_charging_points = {hub_id: [] for hub_id in hub_ids}
        self.hub_parking_spots = {hub_id: [] for hub_id in hub_ids}

        # Contain counter for every hub
        self.hub_total_arrivals = {hub_id: 0 for hub_id in hub_ids}
        self.hub_l4_loaded_departures = {hub_id: 0 for hub_id in hub_ids}

        # Total distance travelled in scenario
        self.order_total_distance = 0

        # Vehicle tracking
        # Contain tuples (timestamp, location, action type, SoC)
        self.vehicle_tracking = {vehicle_id: [] for vehicle_id in vehicle_ids}
        # [energy_kwh, total_km, loaded_km, unloaded_km]
        # H2H loaded/unloaded distance is classified from vehicle state in the
        # event stream. Non-H2H vehicles keep the energy-based classification.
        self.vehicle_stats = {vehicle_id: [0.0, 0.0, 0.0, 0.0] for vehicle_id in vehicle_ids}
        self.active_vehicle_stats = []
        self.edge_usage = {}

        # Order tracking
        # Contain tuples
        self.order_tracking = []

        # Helpers
        # Track start of queue times
        self.hub_charging_queue_arrival = {hub_id: {} for hub_id in hub_ids}
        self.scheduled_pickups = {}

        # track order locations
        self.order_locations = {}

        # track vehicle order mappings für order tracking
        self.vehicle_order_mapping = {vehicle_id: None for vehicle_id in vehicle_ids}

        # track missing energy events for sanity check
        self.missing_energy_events = []

    def __str__(self):
        attributes = [f"{attr}: {value}" for attr, value in self.__dict__.items()]
        return "\n".join(attributes)


class DashboardStats:
    """Processed scenario tables for dashboard views."""
    def __init__(self):
        self.energy_provision_df = None
        self.energy_storage_df = None
        # self.charging_delay_df = None
        # self.parking_delay_df = None
        # self.pickup_delay_df = None
        self.charging_points_df = None
        self.parking_spots_df = None
        self.empty_legs_df = None

        self.hub_stats_df = None
        self.scenario_stats_df = None

        self.vehicle_tracking_df = None
        self.vehicle_stats_df = None
        self.active_vehicles_df = None
        self.order_tracking_df = None
        self.edge_usage_df = None

        self.missing_energy_df = None
        self.incomplete_order_df = None
        self.incomplete_order_list_df = None


@dataclass
class EvaluationStats:
    """Processed statistics used in cross-scenario evaluation."""
    scenario_id: str
