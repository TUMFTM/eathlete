"""Convert tracked events into scenario-level tables and metrics."""

from eathlete.fleet_simulation.postprocessing.models import DashboardStats
from eathlete.fleet_simulation.postprocessing.models import RawScenarioStats
from eathlete.fleet_simulation.params import (
    FACTOR_KWH_TO_JOULE, INITIAL_HUB_SIZE, REGIONAL_TRUCK_WAITING_TIME, REGIONAL_ORDER_WAITING_TIME,
)
from eathlete.utils.access import get_osmnx_graph
from eathlete.utils.schemas import ScenarioData
from eathlete.utils.formatting import round_dynamically, energy_to_soc, seconds_to_timestamp

import pandas as pd
import statistics
import warnings
import networkx as nx

from eathlete.utils.schemas import SCENARIO_STATS_SCHEMA
from collections import deque
from pathlib import Path
from datetime import timedelta


def process_energy_provision(stats: dict, timestep_size, base_timestamp) -> pd.DataFrame:
    """
    Aggregate energy provision by hub and simulation timestep.

    :param stats: Mapping from hub IDs to events whose first two fields are elapsed seconds and energy in joules.
    :param timestep_size: Simulation timestep in seconds.
    :param base_timestamp: Simulation start timestamp used to convert elapsed seconds.
    :return: DataFrame with hub_id, timestamp, energy_charged_kwh, and power_kw.
    """
    records = []
    for hub_id, values in stats.items():
        for event in values:
            if len(event) < 2:
                continue
            timestamp, energy_charged = event[0], event[1]
            records.append((hub_id, seconds_to_timestamp(timestamp, base_timestamp), energy_charged))

    energy_df = pd.DataFrame(records, columns=['hub_id', 'timestamp', 'energy'])

    if energy_df.empty:
        return pd.DataFrame(columns=['hub_id', 'timestamp', 'energy_charged_kwh', 'power_kw'])

    # convert to kWh
    energy_df['energy_charged_kwh'] = energy_df['energy'] / FACTOR_KWH_TO_JOULE

    # Aggregate values that occur at the same timestep for the same hub
    energy_df = energy_df.groupby(['hub_id', 'timestamp'], as_index=False)['energy_charged_kwh'].sum()

    # add power
    energy_df['power_kw'] = (energy_df['energy_charged_kwh'] / timestep_size) * 3600

    return energy_df

def process_energy_storage(hub_energy_provision: dict,
                           hub_energy_storage: dict,
                           base_timestamp,
                           num_charging_points,
                           truck_battery_capacity_kwh: float) -> pd.DataFrame:
    result_columns = ['hub_id', 'timestamp', 'storage_capacity_all_vehicles', 'storage_capacity_connected_vehicles']
    battery_capacity_ws = truck_battery_capacity_kwh * FACTOR_KWH_TO_JOULE
    output_records = []

    for hub_id, provision_events in hub_energy_provision.items():
        base_timestamps = sorted({event[0] for event in provision_events})
        max_chargers = int(num_charging_points.get(hub_id, 0))

        events = sorted(
            hub_energy_storage.get(hub_id, []),
            key=lambda x: (x[0], x[1], str(x[2]))
        )

        vehicles = {}
        idx = 0
        storage_all = 0.0
        storage_connected = 0.0

        # Advance through storage events only once and calculate storage only at
        # timestamps that are returned. Iterating vehicles.values() here keeps
        # the original summation order and therefore preserves exact results.
        for timestamp in base_timestamps:
            state_changed = False
            while idx < len(events) and events[idx][0] <= timestamp:
                state_changed = True
                _, _, vehicle_raw, action, energy_raw = events[idx]
                vehicle_id = str(vehicle_raw)
                prev_state, prev_energy = vehicles.get(vehicle_id, (None, battery_capacity_ws))

                energy_ws = prev_energy
                if pd.notna(energy_raw):
                    parsed_energy = float(energy_raw)
                    if parsed_energy < 0.0:
                        energy_ws = 0.0
                    elif parsed_energy > battery_capacity_ws:
                        energy_ws = battery_capacity_ws
                    else:
                        energy_ws = parsed_energy

                if action == 'remove_vehicle':
                    vehicles.pop(vehicle_id, None)
                    idx += 1
                    continue

                new_state = None if action == 'none' else action
                vehicles[vehicle_id] = (new_state, energy_ws)

                idx += 1

            if state_changed:
                charging_energy_ws = []
                queued_energy_ws = []
                idle_energy_ws = []

                for vehicle_state in vehicles.values():
                    state = vehicle_state[0]
                    energy_ws = vehicle_state[1]
                    if state == 'charging':
                        charging_energy_ws.append(energy_ws)
                    elif state == 'queued':
                        queued_energy_ws.append(energy_ws)
                    elif state == 'idle':
                        idle_energy_ws.append(energy_ws)

                all_energy_ws = charging_energy_ws + queued_energy_ws + idle_energy_ws
                storage_all = sum((battery_capacity_ws - energy) for energy in all_energy_ws) / FACTOR_KWH_TO_JOULE

                charging_count = len(charging_energy_ws)
                free_chargers = 0 if queued_energy_ws else max(max_chargers - charging_count, 0)

                reserve_candidates = idle_energy_ws + queued_energy_ws
                reserve_candidates.sort()  # lowest SoC first
                reserve_energy_ws = reserve_candidates[:free_chargers]

                connected_energy_ws = charging_energy_ws + reserve_energy_ws
                storage_connected = sum((battery_capacity_ws - energy) for energy in connected_energy_ws) / FACTOR_KWH_TO_JOULE

            output_records.append((
                hub_id,
                seconds_to_timestamp(timestamp, base_timestamp),
                storage_all,
                storage_connected
            ))

    energy_storage_df = pd.DataFrame(output_records, columns=result_columns)
    return energy_storage_df.sort_values(['hub_id', 'timestamp']).reset_index(drop=True)

def process_parking_spots(stats: dict, base_timestamp) -> pd.DataFrame:
    """Convert parking deltas (+1/-1) into occupied truck and trailer parking counts over time."""
    records = []

    for hub_id, events in stats.items():
        if not events:
            continue

        sorted_events = sorted(events, key=lambda x: x[0])
        occupied_h2h_truck_spots = 0
        occupied_trailer_spots = 0
        occupied_regional_truck_spots = 0

        for timestamp, h2h_truck_delta, trailer_delta, regional_truck_delta in sorted_events:
            # Guard against malformed input where more leave-events than enter-events are logged.
            occupied_h2h_truck_spots = max(0, occupied_h2h_truck_spots + h2h_truck_delta)
            occupied_trailer_spots = max(0, occupied_trailer_spots + trailer_delta)
            occupied_regional_truck_spots += regional_truck_delta
            records.append((
                hub_id,
                seconds_to_timestamp(timestamp, base_timestamp),
                occupied_h2h_truck_spots,
                occupied_trailer_spots,
                occupied_regional_truck_spots
            ))

    df = pd.DataFrame(records, columns=['hub_id', 'timestamp', 'parking_h2h_trucks_count', 'parking_trailers_count',
                                        'parking_regional_trucks_count'])
    df = df.groupby(['hub_id', 'timestamp'], as_index=False).last()

    return df


_TRANSFER_METRICS = {
    "cross_side_distance_m": "length",
    "cross_side_travel_time_s": "travel_time",
    "cross_side_energy_kwh": "energy_consumption_unloaded",
}


def _related_transfer_routes(graph):
    """Resolve pairs and directed fastest routes without modifying the input graph."""
    nodes = {str(data["hub_id"]): node for node, data in graph.nodes(data=True)}
    partners = {}
    for node, data in graph.nodes(data=True):
        hub, partner = str(data["hub_id"]), str(data.get("related_hub", ""))
        if partner not in nodes or partner == hub:
            continue
        for a, b in ((hub, partner), (partner, hub)):
            if a in partners and partners[a] != b:
                raise ValueError(f"Ambiguous related facilities for {a}")
            partners[a] = b
    routes = {}
    def weight(u, v, data):
        if graph.is_multigraph():
            return min(float(edge["travel_time"]) for edge in data.values())
        return float(data["travel_time"])
    for source, target in sorted(partners.items()):
        try:
            path = nx.shortest_path(graph, nodes[source], nodes[target], weight=weight)
        except nx.NetworkXNoPath:
            warnings.warn(f"No regional transfer route from {source} to {target}; keeping independent balancing.")
            continue
        totals = dict.fromkeys(_TRANSFER_METRICS, 0.0)
        for u, v in zip(path, path[1:]):
            edges = graph[u][v]
            edge = min(edges.values(), key=lambda a: float(a["travel_time"])) if graph.is_multigraph() else edges
            for metric, attribute in _TRANSFER_METRICS.items():
                totals[metric] += float(edge[attribute])
        routes[source, target] = totals
    return partners, routes


def process_empty_legs(parking_events_by_hub: dict, simulation_end_seconds: float, hub_graph=None,
                       arrival_matching: bool = False) -> pd.DataFrame:
    """Count balancing legs, or partition arrival demand into potential pickup matches.

    Arrival matching expires both queues strictly and counts remaining orders as
    unmatched at the horizon. Default legacy departure accounting is unchanged.
    """
    events_by_hub = parking_events_by_hub
    simulation_end = max(0.0, float(simulation_end_seconds))
    partners, routes = _related_transfer_routes(hub_graph) if hub_graph is not None else ({}, {})
    hubs = sorted(set(events_by_hub) | set(partners))
    # Expired entries remain available for same-hub matching, preserving legacy
    # timeout accounting. Cross-side matching uses only unexpired entries.
    queues = {(hub, kind): (deque(), deque()) for hub in hubs for kind in (1, -1)}
    records = {hub: dict(hub_id=hub, empty_legs_waiting_truck=0, empty_legs_waiting_order=0,
                        cross_side_transfers=0, **dict.fromkeys(_TRANSFER_METRICS, 0.0)) for hub in hubs}
    match_columns = ["matched_local_orders", "matched_related_orders", "empty_approach_orders"]
    if arrival_matching:
        for record in records.values():
            record.update(dict.fromkeys(match_columns, 0))
    thresholds = {1: REGIONAL_TRUCK_WAITING_TIME, -1: REGIONAL_ORDER_WAITING_TIME}
    count_columns = {1: "empty_legs_waiting_truck", -1: "empty_legs_waiting_order"}

    def queue_at(hub, kind, timestamp):
        expired, pending = queues[hub, kind]
        while pending and timestamp - pending[0] >= thresholds[kind]:
            expired.append(pending.popleft())
        if arrival_matching:
            records[hub][count_columns[kind]] += len(expired)
            if kind == -1:
                records[hub]["empty_approach_orders"] += len(expired)
            expired.clear()
        return expired, pending

    events = sorted((float(event[0]), hub, index, int(event[3]))
                    for hub, events in events_by_hub.items() for index, event in enumerate(events)
                    if event[3])
    for timestamp, hub, _, delta in events:
        if timestamp > simulation_end or (arrival_matching and timestamp == simulation_end):
            continue
        kind = 1 if delta > 0 else -1
        for _ in range(abs(delta)):
            expired, pending = queue_at(hub, -kind, timestamp)
            if expired:
                expired.popleft()
                records[hub][count_columns[-kind]] += 1
            elif pending:
                pending.popleft()
                if arrival_matching:
                    records[hub]["matched_local_orders"] += 1
            else:
                partner = partners.get(hub)
                source, target = (hub, partner) if kind == 1 else (partner, hub)
                route = routes.get((source, target))
                other = queue_at(partner, -kind, timestamp)[1] if route is not None else None
                if other:
                    other.popleft()
                    records[source]["cross_side_transfers"] += 1
                    if arrival_matching:
                        records[target]["matched_related_orders"] += 1
                    for metric, value in route.items():
                        records[source][metric] += value
                else:
                    queues[hub, kind][1].append(timestamp)
    for hub in hubs:
        for kind in (1, -1):
            expired, pending = queue_at(hub, kind, simulation_end)
            records[hub][count_columns[kind]] += len(expired)
            if arrival_matching and kind == -1:
                records[hub]["empty_approach_orders"] += len(pending)
                records[hub]["empty_legs_waiting_order"] += len(pending)
        records[hub]["empty_legs_total"] = (
            records[hub]["empty_legs_waiting_truck"] + records[hub]["empty_legs_waiting_order"]
            + records[hub]["cross_side_transfers"]
        )
    columns = ["hub_id", "empty_legs_waiting_truck", "empty_legs_waiting_order",
               "cross_side_transfers", *_TRANSFER_METRICS, "empty_legs_total"]
    if arrival_matching:
        columns += match_columns
    return pd.DataFrame(records.values(), columns=columns)


def process_charging_points(stats: dict, base_timestamp):
    records = []

    for hub_id, events in stats.items():
        # sort by timestamp
        events.sort(key=lambda x: x[0])

        curr_occupancy = 0
        curr_queue = 0

        for sim_time, d_occ, d_que in events:
            curr_occupancy += d_occ
            curr_queue = max(0, curr_queue + d_que)  # queue can't be negative, might occur by vehicles starting to charge directly

            records.append({
                'hub_id': hub_id,
                'timestamp': seconds_to_timestamp(sim_time, base_timestamp),
                'occupied_chargers': curr_occupancy,
                'charging_queue': curr_queue
            })

    charging_points_df = pd.DataFrame(records, columns=['hub_id', 'timestamp', 'occupied_chargers', 'charging_queue'])

    # calc vals per hub
    charging_points_df = charging_points_df.groupby(['hub_id', 'timestamp']).last().reset_index()

    return charging_points_df


def calculate_average_delays(delays_dict: dict) -> tuple[dict, float]:
    """
    Calculate average delays from hub time series.

    :param delays_dict: Mapping from hub IDs to lists of timestamp and delay pairs.
    :return: Pair containing average delays by hub and the overall event-weighted average.
    """
    average_delays = {
        hub_id: statistics.fmean([delay for _, delay in delays]) if delays else 0
        for hub_id, delays in delays_dict.items()
    }
    all_delays = [delay for delays in delays_dict.values() for _, delay in delays]
    total_average_delay = statistics.fmean(all_delays) if all_delays else 0
    return average_delays, total_average_delay


def process_hub_stats(max_used_chargers: dict,
                      hub_total_arrivals: dict,
                      incomplete_orders: dict,
                      num_chargers_per_hub: dict,
                      avg_parking_h2h_trucks: dict,
                      avg_parking_trailers: dict,
                      avg_charging_points_in_use: dict,
                      hub_l4_loaded_departures: dict,
                      ) -> pd.DataFrame:
    """Assemble usage statistics for individual hubs."""
    records = []

    # TODO: Load hub-specific variable costs based on location
    # Once hub location-based cost data is available, load it here:
    # hub_variable_costs_df = pd.read_csv('path/to/hub_variable_costs.csv')
    # Expected columns: ['hub_id', 'variable_cost']
    # hub_variable_costs = dict(zip(hub_variable_costs_df['hub_id'], hub_variable_costs_df['variable_cost']))

    for hub_id in dict.fromkeys([*max_used_chargers, *hub_l4_loaded_departures]):
        # TODO: Add location-based variable cost when available
        # if hub_id in hub_variable_costs:
        #     investment_cost += hub_variable_costs[hub_id]

        record = {
            'hub_id': hub_id,
            'available_chargers': int(num_chargers_per_hub.get(hub_id, INITIAL_HUB_SIZE)),
            'max_used_chargers': int(max_used_chargers.get(hub_id, 0)),
            'total_arrivals': int(hub_total_arrivals.get(hub_id, 0)),
            'l4_loaded_departures': int(hub_l4_loaded_departures.get(hub_id, 0)),
            'unexpected_incomplete_orders': int(incomplete_orders.get(hub_id, 0)),
            'avg_idle_trucks': round(float(avg_parking_h2h_trucks.get(hub_id, 0)), 2),
            'avg_parked_trailers': round(float(avg_parking_trailers.get(hub_id, 0)), 2),
            'avg_chargers_in_use': round(float(avg_charging_points_in_use.get(hub_id, 0)), 2)
        }
        records.append(record)

    hub_stats = pd.DataFrame(records)

    return hub_stats


def process_vehicle_tracking(vehicle_tracking: dict, initial_socs: dict,  truck_battery_capacity, timestep_size, base_timestamp) -> pd.DataFrame:
    records = []
    for vehicle_id, data in vehicle_tracking.items():
        current_soc = initial_socs[vehicle_id]  # not all events contain SoC data, use previous SoC if required
        # Ensure SoC propagation happens in chronological order per vehicle.
        for data_point in sorted(data, key=lambda x: x[0]):
            timestamp, location, event, energy_ws = data_point
            if energy_ws is not None:
                soc = energy_to_soc(float(energy_ws), truck_battery_capacity)
                current_soc = soc
            else:
                soc = current_soc

            if event == 'hub_arrival':
                timestamp -= timestep_size  # hub arrival is logged always one timestamp later
            records.append((vehicle_id, seconds_to_timestamp(timestamp, base_timestamp), location, event, soc))

    df = pd.DataFrame(records, columns=['vehicle_id', 'timestamp', 'location', 'event', 'soc'])
    df = df.sort_values(by=['vehicle_id', 'timestamp'])
    df['soc'] = df.groupby('vehicle_id')['soc'].ffill()
    return df


def process_order_tracking(order_tracking: list, base_timestamp) -> pd.DataFrame:
    records = []
    for (timestamp, order_id, event_type, location, vehicle_id) in order_tracking:
        records.append((order_id, seconds_to_timestamp(timestamp, base_timestamp), event_type, location, vehicle_id))

    df = pd.DataFrame(records, columns=['order_id', 'timestamp', 'event', 'location', 'vehicle'])
    df = df.sort_values(by=['order_id', 'timestamp'])

    # Drop the first "hub_departure" for orders whose id does not start with "hub_order"
    non_hub_order = ~df["order_id"].str.startswith("hub_order")
    is_hub_departure = df["event"].eq("hub_departure")
    first_hub_departure_in_order = (
        is_hub_departure.groupby(df["order_id"]).cumsum().eq(1)
    )
    df = df[~(non_hub_order & first_hub_departure_in_order & is_hub_departure)]

    df['location'] = df['location'].ffill()  # fill missing locations
    return df


def process_vehicle_stats(vehicle_stats: dict) -> pd.DataFrame:
    vehicle_stats_records = []
    for vehicle_id, data in vehicle_stats.items():
        vehicle_energy_consumption, vehicle_total_distance, vehicle_loaded_distance, vehicle_unloaded_distance = data
        vehicle_stats_records.append((vehicle_id, vehicle_energy_consumption, vehicle_total_distance,
                                      vehicle_loaded_distance, vehicle_unloaded_distance))

    df = pd.DataFrame(vehicle_stats_records, columns=['vehicle_id', 'consumed_energy_kwh', 'driven_distance_total_km',
                                              'driven_distance_loaded_km', 'driven_distance_unloaded_km'])
    return df


def process_vehicle_usage(vehicle_tracking_df: pd.DataFrame, num_h2h_trucks: int):
    """Derive vehicle activity from tracked events."""
    h2h_logs = vehicle_tracking_df[vehicle_tracking_df['vehicle_id'].str.contains('h2h_truck')].copy()

    # handle empty dfs for scenario without L4 traffic
    if h2h_logs.empty:
        return {"average_l4_trucks_in_use": 0.0, "max_num_l4_trucks_in_use": 0}

    # detect changes in truck states
    h2h_logs["idle_change"] = 0
    h2h_logs.loc[h2h_logs['event'] == 'idle_start', 'idle_change'] = 1
    h2h_logs.loc[h2h_logs['event'] == 'idle_end', 'idle_change'] = -1

    vehicle_usage_df = h2h_logs.groupby('timestamp')['idle_change'].sum().reset_index()
    vehicle_usage_df = vehicle_usage_df.sort_values('timestamp')
    vehicle_usage_df['num_idle_trucks'] = vehicle_usage_df['idle_change'].cumsum()
    vehicle_usage_df['num_busy_trucks'] = num_h2h_trucks - vehicle_usage_df['num_idle_trucks']

    vehicle_usage_df = vehicle_usage_df[['timestamp', 'num_busy_trucks', 'num_idle_trucks']]
    # drop last row since in the last timestep, all idle activities end
    vehicle_usage_df = vehicle_usage_df.iloc[:-1]
    if vehicle_usage_df.empty:
        return {"average_l4_trucks_in_use": 0.0, "max_num_l4_trucks_in_use": 0}

    # calc time-dependent average usage of trucks
    vehicle_usage_df['duration'] = vehicle_usage_df['timestamp'].diff().shift(-1)
    vehicle_usage_df['duration_sec'] = vehicle_usage_df['duration'].dt.total_seconds()
    vehicle_usage_df['busy_time_product'] = vehicle_usage_df['num_busy_trucks'] * vehicle_usage_df['duration_sec']
    total_duration = vehicle_usage_df['duration_sec'].sum()
    if pd.isna(total_duration) or total_duration <= 0:
        time_weighted_avg = 0.0
    else:
        time_weighted_avg = vehicle_usage_df['busy_time_product'].sum() / total_duration
        if pd.isna(time_weighted_avg):
            time_weighted_avg = 0.0
    # calc num of idle trucks at max usage
    max_num_trucks_in_use = vehicle_usage_df['num_busy_trucks'].max()
    if pd.isna(max_num_trucks_in_use):
        max_num_trucks_in_use = 0

    return {"average_l4_trucks_in_use": float(time_weighted_avg), "max_num_l4_trucks_in_use": int(max_num_trucks_in_use)}


def process_missing_energy(missing_energy_events: list, base_timestamp):
    df = pd.DataFrame(missing_energy_events, columns=['timestamp', 'vehicle', 'link', 'missing_energy'])
    df['timestamp'] = base_timestamp + pd.to_timedelta(df["timestamp"], unit="s")
    return df


def process_incomplete_orders(order_tracking_df: pd.DataFrame, scenario_data: ScenarioData):
    incomplete_orders = order_tracking_df.drop_duplicates(subset=['order_id'], keep='last')
    # orders with logged 'arrival' are complete
    incomplete_orders = incomplete_orders[incomplete_orders['event'] != 'regional_leg_arrival']
    incomplete_orders = incomplete_orders[incomplete_orders['event'] != 'non_hub_order_arrival']

    eta_df = pd.read_parquet(Path(scenario_data.paths["input"], "eta_tracker.parquet"))
    incomplete_orders = incomplete_orders.merge(eta_df, on='order_id', how='left')
    incomplete_orders['completion_expected'] = incomplete_orders['eta'] < scenario_data.end_date
    incomplete_orders['hub_order'] = incomplete_orders['order_id'].str.startswith('hub_order')

    # clean the location col
    incomplete_orders['location'] = incomplete_orders['location'].str[-12:]
    hub_based_incomplete_orders = (
        incomplete_orders.groupby('location', as_index=False)
        .agg(
            incomplete_orders=('order_id', 'count'),
            unexpected_incomplete_orders=('completion_expected', 'sum'),
            hub_orders=('hub_order', 'sum'),
            unexpected_incomplete_hub_orders=('completion_expected',
                                     lambda x: (x & incomplete_orders.loc[x.index, 'hub_order']).sum())
        )
    )

    hub_based_incomplete_orders['expected_incomplete_orders'] = (
            hub_based_incomplete_orders['incomplete_orders'] -
            hub_based_incomplete_orders['unexpected_incomplete_orders']
    )

    hub_based_incomplete_orders['expected_incomplete_hub_orders'] = (
            hub_based_incomplete_orders['hub_orders'] -
            hub_based_incomplete_orders['unexpected_incomplete_hub_orders']
    )

    hub_based_incomplete_orders['unexpected_incomplete_non_hub_orders'] = hub_based_incomplete_orders[
                                                                              'unexpected_incomplete_orders'] - \
                                                                          hub_based_incomplete_orders[
                                                                              'unexpected_incomplete_hub_orders']

    hub_based_incomplete_orders = hub_based_incomplete_orders[['location', 'incomplete_orders',
                                                               'unexpected_incomplete_orders',
                                                               'unexpected_incomplete_hub_orders',
                                                               'unexpected_incomplete_non_hub_orders']]

    unexpected_incomplete_orders = incomplete_orders[incomplete_orders['completion_expected'] == True]

    return hub_based_incomplete_orders, unexpected_incomplete_orders


def process_charging_point_utilization(charging_points_df: pd.DataFrame, scenario_data: ScenarioData):
    max_used_chargers = charging_points_df.groupby('hub_id')['occupied_chargers'].max()
    max_used_chargers = max_used_chargers.to_dict()

    charging_points_df = charging_points_df.sort_values(['hub_id', 'timestamp'])
    charging_points_df['next_ts'] = charging_points_df.groupby('hub_id')['timestamp'].shift(-1).fillna(scenario_data.end_date)
    charging_points_df['duration'] = (charging_points_df['next_ts'] - charging_points_df['timestamp']).dt.total_seconds()

    # weighted usage
    charging_points_df['weighted'] = charging_points_df['occupied_chargers'] * charging_points_df['duration']
    # aggregate
    avg_charging = (
        charging_points_df.groupby('hub_id')
        .agg(
            total_weighted=('weighted', 'sum'),
            total_time=('duration', 'sum')
        )
    )

    avg_charging['avg_charging_points_in_use'] = (
            avg_charging['total_weighted'] / avg_charging['total_time']
    )

    avg_charging = avg_charging[['avg_charging_points_in_use']].reset_index()
    avg_charging_points_in_use = avg_charging.set_index('hub_id')['avg_charging_points_in_use'].to_dict()

    return max_used_chargers, avg_charging_points_in_use


def process_unexpected_incomplete_orders(incomplete_order_df: pd.DataFrame):
    unexpected_incomplete_orders = incomplete_order_df.set_index('location')['unexpected_incomplete_orders'].fillna(0)
    unexpected_incomplete_orders = unexpected_incomplete_orders.to_dict()
    return unexpected_incomplete_orders


def process_avg_parking_utilization(parking_spots_df: pd.DataFrame, scenario_data: ScenarioData):
    parking_spots_df = parking_spots_df.sort_values(['hub_id', 'timestamp'])
    parking_spots_df['next_ts'] = parking_spots_df.groupby('hub_id')['timestamp'].shift(-1).fillna(scenario_data.end_date)
    # duration in seconds
    parking_spots_df['duration'] = (parking_spots_df['next_ts'] - parking_spots_df['timestamp']).dt.total_seconds()
    # weighted averages per hub
    avg_parking = (
        parking_spots_df.assign(
            weighted_h2h=parking_spots_df['parking_h2h_trucks_count'] * parking_spots_df['duration'],
            weighted_trailers=parking_spots_df['parking_trailers_count'] * parking_spots_df['duration'],
        )
        .groupby('hub_id')
        .agg(
            avg_parking_h2h_trucks=('weighted_h2h', lambda x: x.sum()),
            avg_parking_trailers=('weighted_trailers', lambda x: x.sum()),
            total_time=('duration', 'sum'),
        )
    )

    avg_parking['avg_parking_h2h_trucks'] /= avg_parking['total_time']
    avg_parking['avg_parking_trailers'] /= avg_parking['total_time']

    avg_parking = avg_parking.drop(columns='total_time').reset_index()
    avg_parking_h2h_trucks = avg_parking.set_index('hub_id')['avg_parking_h2h_trucks'].to_dict()
    avg_parking_trailers = avg_parking.set_index('hub_id')['avg_parking_trailers'].to_dict()

    return avg_parking_h2h_trucks, avg_parking_trailers

def process_active_vehicles(active_vehicles: list, base_timestamp, num_l4_trucks):
    active_vehicles_df = (
        pd.DataFrame(active_vehicles, columns=["seconds", "diff"])
        .groupby("seconds", as_index=False)["diff"].sum()
        .sort_values("seconds")
    )

    active_vehicles_df["active_vehicles"] = active_vehicles_df["diff"].cumsum()
    active_vehicles_df["active_vehicles"] = active_vehicles_df["active_vehicles"] + num_l4_trucks
    active_vehicles_df["timestamp"] = base_timestamp + pd.to_timedelta(active_vehicles_df["seconds"], unit="s")

    active_vehicles_df = active_vehicles_df[["timestamp", "active_vehicles"]]
    active_vehicles_df = active_vehicles_df[:-1]

    return active_vehicles_df


def process_edge_usage(edge_usage: dict) -> pd.DataFrame:
    """Summarize how often vehicles traverse network edges."""
    records = [
        (from_osm_id, to_osm_id, usage_count)
        for (from_osm_id, to_osm_id), usage_count in edge_usage.items()
    ]

    return (
        pd.DataFrame(records, columns=['from_osm_id', 'to_osm_id', 'usage_count'])
        .sort_values(['from_osm_id', 'to_osm_id'])
        .reset_index(drop=True)
    )


def process_stats(stats: RawScenarioStats, scenario_data: ScenarioData) -> DashboardStats:
    """
    Convert raw event tracking records into scenario statistics.

    :param stats: Raw statistics accumulated by the event processor.
    :param scenario_data: Scenario settings and network metadata used to interpret the events.
    :return: DashboardStats containing the processed scenario tables.
    """
    final_stats = DashboardStats()
    truck_battery_capacity = scenario_data.truck_battery_capacity
    # Use the charger capacities that were actually simulated. Optimization
    # runs provide either quasi-infinite initial capacities or optimized
    # capacities; plain scenario runs fall back to the network configuration.
    num_chargers_per_hub = scenario_data.opt_params.get(
        'num_chargers',
        scenario_data.network_data.num_plugs,
    )
    base_timestamp = scenario_data.start_date
    timestep_size = scenario_data.fleet_simulation_params["timestep_size"]
    num_h2h_trucks = scenario_data.fleet_simulation_params["num_autonomous_trucks"]

    vehicle_data = pd.read_parquet(Path(scenario_data.paths['input'], 'vehicles.parquet'))
    initial_socs = vehicle_data.set_index("vehicle_id")['initial_soc'].to_dict()

    # Data over time
    final_stats.energy_provision_df = process_energy_provision(stats.hub_energy_provision, timestep_size, base_timestamp)
    final_stats.charging_points_df = process_charging_points(stats.hub_charging_points, base_timestamp)
    final_stats.parking_spots_df = process_parking_spots(stats.hub_parking_spots, base_timestamp)
    final_stats.empty_legs_df = process_empty_legs(
        stats.hub_parking_spots,
        (scenario_data.end_date - scenario_data.start_date).total_seconds(),
        hub_graph=get_osmnx_graph(scenario_data.network_data.paths["hub_network"]),
    )

    # Vehicle data over time
    final_stats.vehicle_tracking_df = process_vehicle_tracking(stats.vehicle_tracking, initial_socs, truck_battery_capacity, timestep_size, base_timestamp)
    final_stats.vehicle_stats_df = process_vehicle_stats(stats.vehicle_stats)
    final_stats.active_vehicles_df = process_active_vehicles(stats.active_vehicle_stats, base_timestamp, num_h2h_trucks)
    final_stats.edge_usage_df = process_edge_usage(stats.edge_usage)

    # order tracking over time
    final_stats.order_tracking_df = process_order_tracking(stats.order_tracking, base_timestamp)

    # incomplete order tracking
    final_stats.incomplete_order_df, final_stats.incomplete_order_list_df = process_incomplete_orders(final_stats.order_tracking_df, scenario_data)

    # missing energy events for sanity check
    final_stats.missing_energy_df = process_missing_energy(stats.missing_energy_events, base_timestamp)

    # available energy_storage at hubs
    final_stats.energy_storage_df = process_energy_storage(
        stats.hub_energy_provision,
        stats.hub_energy_storage,
        base_timestamp,
        num_chargers_per_hub,
        truck_battery_capacity
    )

    # Hub stats - calculate average delays
    average_hub_charging_delays, average_total_charging_delay = calculate_average_delays(stats.hub_charging_delays)
    average_hub_pickup_delays, average_total_pickup_delay = calculate_average_delays(stats.hub_pickup_delay)
    max_used_charging_points, avg_charging_points_in_use = process_charging_point_utilization(final_stats.charging_points_df, scenario_data)
    incomplete_order_dict = process_unexpected_incomplete_orders(final_stats.incomplete_order_df)
    avg_parking_h2h_trucks, avg_parking_trailers = process_avg_parking_utilization(final_stats.parking_spots_df, scenario_data)

    final_stats.hub_stats_df = process_hub_stats(max_used_charging_points,
                                                 stats.hub_total_arrivals,
                                                 incomplete_order_dict,
                                                 num_chargers_per_hub,
                                                 avg_parking_h2h_trucks,
                                                 avg_parking_trailers,
                                                 avg_charging_points_in_use,
                                                 stats.hub_l4_loaded_departures)

    # calc number of max used vehicles (relevant for optimization)
    truck_usage_stats = process_vehicle_usage(final_stats.vehicle_tracking_df.copy(), num_h2h_trucks)

    df = pd.DataFrame({
        'network_id': [scenario_data.network_id],
        'scenario_id': [scenario_data.scenario_id],
        'include_transit_traffic': [scenario_data.include_transit_traffic],
        'truck_battery_capacity': [scenario_data.truck_battery_capacity],
        'reference_year': [scenario_data.reference_year],
        'share_hub_based': [scenario_data.share_hub_based],
        'num_autonomous_trucks': [scenario_data.fleet_simulation_params['num_autonomous_trucks']],
        'scenario_type': [scenario_data.scenario_type],
        'charging_power_kw': [scenario_data.charging_power],
        'min_soc': [scenario_data.fleet_simulation_params['min_soc']],
        'opt_chargers': [scenario_data.opt_params['opt_chargers_factor']],
        'opt_vehicles': [scenario_data.opt_params['opt_vehicles_factor']],
        'timestep_size': [scenario_data.fleet_simulation_params['timestep_size']],
        'start_date': [scenario_data.start_date],
        'end_date': [scenario_data.end_date],
        'unexpected_incomplete_orders': [final_stats.incomplete_order_df['unexpected_incomplete_orders'].sum()],
        'avg_l4_trucks_in_use': [truck_usage_stats['average_l4_trucks_in_use']],
        'max_num_l4_trucks_in_use': [truck_usage_stats['max_num_l4_trucks_in_use']],
        'available_l4_trucks': [scenario_data.fleet_simulation_params['num_autonomous_trucks']],
        'avg_charging_delay': [str(timedelta(seconds=int(average_total_charging_delay)))],
        'avg_pickup_delay': [str(timedelta(seconds=int(average_total_pickup_delay)))],
        'preprocessing_time_s': [0.0],
        'simulation_time_s': [0.0],
        'postprocessing_time_s': [0.0],
        'total_processing_time_s': [0.0]
    })

    final_stats.scenario_stats_df = df.astype(SCENARIO_STATS_SCHEMA)

    dataframes_to_process = [
        final_stats.charging_points_df,
        final_stats.energy_provision_df,
        final_stats.energy_storage_df,
        final_stats.hub_stats_df,
        final_stats.order_tracking_df,
        final_stats.parking_spots_df,
        final_stats.vehicle_tracking_df,
        final_stats.vehicle_stats_df,
        final_stats.edge_usage_df,
        final_stats.empty_legs_df,
        final_stats.scenario_stats_df,
        final_stats.missing_energy_df,
        final_stats.incomplete_order_df,
        final_stats.incomplete_order_list_df,
        final_stats.active_vehicles_df
    ]

    for df_to_round in dataframes_to_process:
        float_cols = df_to_round.select_dtypes(include=['float']).columns
        df_to_round[float_cols] = df_to_round[float_cols].map(round_dynamically)

    return final_stats
