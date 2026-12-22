from eathlete.utils.access import get_osmnx_graph, get_scenario_data
from eathlete.utils.sql import query_df_from_db, push_df_to_db, run_sql_statement, db_transaction
from eathlete.preprocessing.config import HUB_SOC_BUFFER, LEN_DRIVING_STINT, SOC_BUFFER
from eathlete.utils.schemas import ScenarioData
from eathlete.utils.parameterization import get_break_duration

import pandas as pd
from pathlib import Path


class SwapGenerator:
    """
    Find tractor swap points on hub routes using loaded and unloaded energy consumption.

    :param scenario_data: Scenario configuration including the network ID and truck battery capacity.
    :param use_cached_data: Whether to reuse cached route data.
    """
    def __init__(self, scenario_data: ScenarioData, use_cached_data=False):
        self.scenario_data = scenario_data
        self.use_cached_data = use_cached_data
        graph_path = Path(self.scenario_data.network_data.paths["hub_network_dir"], "hub_network.graphml")
        self.hub_network = get_osmnx_graph(graph_path)
        network_id = self.scenario_data.network_data.network_id
        self.routes = query_df_from_db("query_hub_based_routes",
                                       cache_result=False,
                                       params={"network_id": network_id})
        if len(self.routes) == 0:
            raise Exception(f"No routes found, please ensure that there are preprocessed routes for "
                            f"network {network_id} available.")

    def calc_swap_hubs(self, *, connection=None):
        """
        Calculate tractor swaps for eligible hub routes and replace the scenario's stored swap points.

        :param connection: Optional active database connection for the replacement transaction.
        :return: DataFrame with loaded and unloaded swap points by route, or None for a non-hub scenario.
        """
        if self.scenario_data.scenario_type != "hub":
            print(f"No hub-based orders in scenario {self.scenario_data.scenario_id}, skipping swap calculation.")
            return None

        swap_df = self.routes.loc[
            self.routes["chargers_on_route"].map(
                lambda route: isinstance(route, (list, tuple)) and len(route) > 1
            )
            & self.routes["origin_hub_id"].notna()
            & self.routes["destination_hub_id"].notna()
            & self.routes["origin_hub_id"].ne(self.routes["destination_hub_id"])
        ].copy()
        swap_df["scenario_id"] = self.scenario_data.scenario_id

        swap_cache = {}
        for route_nodes in swap_df["chargers_on_route"]:
            route_key = tuple(route_nodes)
            if route_key in swap_cache:
                continue
            # use a small buffer soc to avoid infeasibilities due to small numeric deviations
            battery_capacity = self.scenario_data.truck_battery_capacity
            swaps_loaded = self._calc_route_swap_hubs(route_nodes, battery_capacity, "loaded")
            swaps_unloaded = self._calc_route_swap_hubs(route_nodes, battery_capacity, "unloaded")
            swap_cache[route_key] = (swaps_loaded, swaps_unloaded)

        swap_df["swap_points_loaded"] = [swap_cache[tuple(route)][0] for route in swap_df["chargers_on_route"]]
        swap_df["swap_points_unloaded"] = [swap_cache[tuple(route)][1] for route in swap_df["chargers_on_route"]]

        swap_df = swap_df[["route_id", "origin_osm_id", "destination_osm_id", "origin_hub_id",
                           "destination_hub_id", "scenario_id", "swap_points_loaded", "swap_points_unloaded"]]

        with db_transaction(connection) as connection:
            run_sql_statement("del_scenario_swap_hubs",
                              params={"scenario_id": self.scenario_data.scenario_id}, connection=connection)
            push_df_to_db("push_swap_hubs", swap_df,
                          json_cols=["swap_points_loaded", "swap_points_unloaded"], connection=connection)

        return swap_df

    def _calc_route_swap_hubs(self, route: list, battery_capacity: float, modality: str):
        """
        Find tractor swap points along one route.

        :param route: Ordered list of network node IDs.
        :param battery_capacity: Truck battery capacity in kWh.
        :param modality: Either loaded or unloaded, which selects the energy consumption field.
        :return: Ordered list of swap event dictionaries.
        """
        # track travel time and remaining SoC
        remaining_battery_capacity = battery_capacity
        travel_time = 0

        swaps = []

        for u, v in zip(route[:-1], route[1:]):
            for key, edge_data in self.hub_network[u][v].items():
                remaining_battery_capacity -= edge_data[f"energy_consumption_{modality}"]
                travel_time += edge_data["travel_time"]
                if remaining_battery_capacity <= (battery_capacity * HUB_SOC_BUFFER):
                    remaining_energy = remaining_battery_capacity + edge_data[f"energy_consumption_{modality}"]
                    energy_consumed = battery_capacity - remaining_energy
                    swap_soc = remaining_energy / battery_capacity
                    leg_duration = travel_time - edge_data["travel_time"]

                    # add data to list
                    swaps.append({"osm_id": u, "hub_id": self.hub_network.nodes[u]["hub_id"],
                                  "remaining_energy": remaining_energy,"energy_consumed": energy_consumed,
                                  "swap_soc": swap_soc, "leg_duration": leg_duration})

                    # reset counters
                    # for loop is already at the end of the edge, consider this for calculation
                    remaining_battery_capacity = battery_capacity - edge_data[f"energy_consumption_{modality}"]
                    travel_time = edge_data["travel_time"]

        if len(swaps) == 0:
            swaps = None

        return swaps


def _charging_energy(capacity: float, remaining_energy: float, next_leg_energy: float) -> float:
    target_energy = min(capacity, next_leg_energy + capacity * SOC_BUFFER)
    return max(0.0, target_energy - remaining_energy)


class ChargingStopGenerator:
    """Determine charging stops along conventional truck routes."""
    def __init__(self, scenario_data: ScenarioData, hub_network):
        self.hub_network = hub_network
        self.truck_battery_capacity = scenario_data.truck_battery_capacity
        self.charging_power = scenario_data.charging_power

    def calc_charging_stops(self, routes: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate conventional charging stops and travel times for each route.

        :param routes: Route table with IDs, region pairs, charger data, and travel times in seconds.
        :return: DataFrame of route IDs, region pairs, stops, and travel times by load and driving mode.
        """
        charging_stops = []
        for row_tuple in routes.itertuples(index=False):
            row = row_tuple._asdict()
            row_data = {col: row[col] for col in ["route_id", "loading_region", "unloading_region"]}

            if not row["chargers_on_route"]:
                travel_time = row["travel_time_route"]
                row_data['stops_loaded_manual'] = None
                row_data['travel_time_loaded_manual'] = travel_time
                row_data['stops_unloaded_manual'] = None
                row_data['travel_time_unloaded_manual'] = travel_time
                row_data['stops_loaded_l5'] = None
                row_data['travel_time_loaded_l5'] = travel_time
                row_data['stops_unloaded_l5'] = None
                row_data['travel_time_unloaded_l5'] = travel_time

            else:
                route_edges = self._get_route_edges(row["chargers_on_route"])

                loaded_manual = self._calc_route_charging_stops(row, route_edges, "loaded", "manual")
                row_data['stops_loaded_manual'] = loaded_manual["stops"]
                row_data['travel_time_loaded_manual'] = loaded_manual["travel_time"]

                unloaded_manual = self._calc_route_charging_stops(row, route_edges, "unloaded", "manual")
                row_data['stops_unloaded_manual'] = unloaded_manual["stops"]
                row_data['travel_time_unloaded_manual'] = unloaded_manual["travel_time"]

                loaded_l5 = self._calc_route_charging_stops(row, route_edges, "loaded", "automatic")
                row_data['stops_loaded_l5'] = loaded_l5["stops"]
                row_data['travel_time_loaded_l5'] = loaded_l5["travel_time"]

                unloaded_l5 = self._calc_route_charging_stops(row, route_edges, "unloaded", "automatic")
                row_data['stops_unloaded_l5'] = unloaded_l5["stops"]
                row_data['travel_time_unloaded_l5'] = unloaded_l5["travel_time"]

            charging_stops.append(row_data)

        return pd.DataFrame(charging_stops, columns=[
            "route_id", "loading_region", "unloading_region",
            "stops_loaded_manual", "travel_time_loaded_manual",
            "stops_unloaded_manual", "travel_time_unloaded_manual",
            "stops_loaded_l5", "travel_time_loaded_l5",
            "stops_unloaded_l5", "travel_time_unloaded_l5",
        ])

    def _get_route_edges(self, route: list):
        route_edges = []
        for u, v in zip(route[:-1], route[1:]):
            for _, edge_data in self.hub_network[u][v].items():
                route_edges.append((
                    u,
                    self.hub_network.nodes[u]["hub_id"],
                    edge_data["travel_time"],
                    edge_data["energy_consumption_loaded"],
                    edge_data["energy_consumption_unloaded"],
                    edge_data["length"],
                ))
        return route_edges

    def _plan_off_highway_stops(self, break_type, travel_time, energy_demand, remaining_energy,
                                stint_duration, num_breaks, *, manual):
        """Calculate charging stops before or after highway driving from section totals."""
        capacity = self.truck_battery_capacity
        reserve = capacity * SOC_BUFFER
        remaining_fraction = 1.0
        energy_charged = stop_duration = 0.0
        stops_taken = 0

        while remaining_fraction > 0:
            # Distribute energy demand over driving time using the section totals.
            # Stop at the recharge threshold or when the next driver break is due.
            charge_at = (max(0.0, remaining_energy - reserve) / energy_demand
                         if energy_demand > 0 else float("inf"))
            break_at = (max(0.0, LEN_DRIVING_STINT - stint_duration) / travel_time
                        if manual and travel_time > 0 else float("inf"))
            driven = min(charge_at, break_at)
            # Reaching the section boundary does not itself require a stop.
            if remaining_fraction <= driven + 1e-12:
                remaining_energy -= remaining_fraction * energy_demand
                stint_duration += remaining_fraction * travel_time
                break
            remaining_energy -= driven * energy_demand

            # Recharge to full at the threshold. A driver break alone adds no energy.
            charge = 0.0
            if charge_at <= break_at + 1e-12:
                charge = capacity - remaining_energy
                remaining_energy = capacity
            break_duration = get_break_duration(num_breaks + stops_taken) if manual else 0
            # Charging and the driver's break happen at the same time.
            stop_duration += max(break_duration, charge / self.charging_power * 3600)
            energy_charged += charge
            stops_taken += 1
            stint_duration = 0.0
            remaining_fraction -= driven

        if not stops_taken:
            return None, remaining_energy, stint_duration
        stop = {
            "break_type": break_type,
            "energy_charged": energy_charged,
            "num_breaks_taken": stops_taken,
            "charging_duration": energy_charged / self.charging_power * 3600,
            "stop_duration": stop_duration,
        }
        return stop, remaining_energy, stint_duration

    def _calc_route_charging_stops(self, route_data: dict, route_edges: list,
                                   loading_modality: str, driving_modality: str):
        # track charging stops on and off highway
        route_charging_stops = []
        get_break_duration_fn = get_break_duration
        energy_index = 3 if loading_modality == "loaded" else 4
        capacity = self.truck_battery_capacity
        manual = driving_modality == "manual"

        # Pre-highway charging stops
        # Start full and carry the remaining energy and driving time into the highway.
        travel_time = route_data["travel_time_first_leg"]
        before_highway, remaining_energy, stint_duration = self._plan_off_highway_stops(
            "before_highway", travel_time, route_data[f"ec_first_leg_{loading_modality}_kwh"],
            capacity, 0, 0, manual=manual,
        )
        num_breaks = 0
        current_travel_time = travel_time
        if before_highway:
            route_charging_stops.append(before_highway)
            num_breaks = before_highway["num_breaks_taken"]
            current_travel_time += before_highway["stop_duration"]

        # calculate on-highway charging points
        adjusted_battery_capacity = (1 - SOC_BUFFER) * capacity
        remaining_distance_to_destination = route_data["len_last_leg"] + sum(edge[5] for edge in route_edges)
        remaining_travel_time_to_destination = route_data["travel_time_last_leg"] + sum(edge[2] for edge in route_edges)
        post_highway_energy = route_data[f"ec_last_leg_{loading_modality}_kwh"]
        remaining_consumption_to_destination = post_highway_energy + sum(edge[energy_index] for edge in route_edges)
        stint_limit = LEN_DRIVING_STINT if manual else float("inf")

        def next_stop(start, available_energy, available_time):
            leg_energy = leg_time = 0.0
            for index in range(start, len(route_edges)):
                edge = route_edges[index]
                demand = leg_energy + edge[energy_index]
                leg_time += edge[2]
                if (leg_time > available_time
                        or _charging_energy(capacity, available_energy, demand) > 1e-9
                        or (index > start and demand > adjusted_battery_capacity + 1e-9)):
                    return index, leg_energy
                leg_energy = demand
            return len(route_edges), leg_energy

        stop_index, _ = next_stop(0, remaining_energy, stint_limit - stint_duration)
        for index, edge in enumerate(route_edges):
            osm_id, hub_id, travel_time = edge[:3]
            energy_cost = edge[energy_index]
            if energy_cost > capacity or travel_time > stint_limit:
                raise ValueError(f"Route {route_data['route_id']} ({loading_modality}, {driving_modality}) "
                                 f"cannot traverse the highway edge from {osm_id}.")

            if index == stop_index:
                stop_index, leg_energy = next_stop(index, capacity, stint_limit)
                energy_consumed = _charging_energy(capacity, remaining_energy, leg_energy)
                if energy_consumed <= 1e-9:
                    energy_consumed = 0.0
                charging_duration = energy_consumed / self.charging_power * 3600
                break_duration = get_break_duration_fn(num_breaks) if manual else 0
                stop_duration = max(charging_duration, break_duration)
                departure_time = current_travel_time + stop_duration
                break_type = "break required" if manual else "charging required"

                stop = {
                    "break_type": break_type,
                    "osm_id": osm_id,
                    "hub_id": hub_id,
                    "remaining_energy": remaining_energy,
                    "energy_consumed": energy_consumed,
                    "remaining_soc": remaining_energy / self.truck_battery_capacity,
                    "stint_duration": stint_duration,
                    "arrival_time": current_travel_time,
                    "departure_time": departure_time,
                    "stop_duration": stop_duration,
                    "charging_duration": charging_duration,
                    "remaining_distance_to_destination": remaining_distance_to_destination,
                    "remaining_travel_time_to_destination": remaining_travel_time_to_destination,
                    "remaining_consumption_to_destination": remaining_consumption_to_destination,
                    "remaining_highway_energy": remaining_consumption_to_destination - post_highway_energy,
                }
                if manual or energy_consumed:
                    route_charging_stops.append(stop)

                remaining_energy += energy_consumed
                current_travel_time = departure_time
                stint_duration = 0
                num_breaks += int(manual)

            remaining_energy -= energy_cost
            stint_duration += travel_time
            current_travel_time += travel_time
            remaining_distance_to_destination -= edge[5]
            remaining_travel_time_to_destination -= edge[2]
            remaining_consumption_to_destination -= edge[energy_index]

        # Post-highway charging stops
        # Continue from the projected battery energy and driving time at the highway exit.
        travel_time_last_leg = route_data["travel_time_last_leg"]
        after_highway, _, _ = self._plan_off_highway_stops(
            "after_highway", travel_time_last_leg, post_highway_energy,
            remaining_energy, stint_duration, num_breaks, manual=manual,
        )
        if after_highway:
            route_charging_stops.append(after_highway)
            current_travel_time += after_highway["stop_duration"]

        return {"stops": route_charging_stops or None, "travel_time": current_travel_time + travel_time_last_leg}




if __name__ == "__main__":
    scn_data = get_scenario_data("s-t01")
    sg = SwapGenerator(scn_data)
    swap_hubs = sg.calc_swap_hubs()
