from eathlete.utils.access import get_osmnx_graph, get_scenario_data
from eathlete.utils.sql import query_df_from_db, push_df_to_db, run_sql_statement, db_transaction
from eathlete.preprocessing.config import DOD_OFF_HIGHWAY, LEN_DRIVING_STINT, SOC_BUFFER
from eathlete.utils.schemas import ScenarioData
from eathlete.utils.parameterization import get_required_total_break_time, get_break_duration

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
                if remaining_battery_capacity <= (battery_capacity * SOC_BUFFER):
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

    def _calc_route_charging_stops(self, route_data: dict, route_edges: list,
                                   loading_modality: str, driving_modality: str):
        # track charging stops on and off highway
        route_charging_stops = []
        get_break_duration_fn = get_break_duration
        get_required_total_break_time_fn = get_required_total_break_time
        energy_index = 3 if loading_modality == "loaded" else 4

        # calculate pre-highway charging
        # simplifying assumption: before entering and after leaving the highway, trucks are always charged from DOD% SoC to 100% SoC
        adjusted_battery_capacity = (1 - DOD_OFF_HIGHWAY) * self.truck_battery_capacity

        # get the energy required to arrive at the highway
        energy_consumption_first_leg = route_data[f"ec_first_leg_{loading_modality}_kwh"]
        consumed_battery_loads = int(energy_consumption_first_leg / adjusted_battery_capacity)

        # get number of required driver breaks
        travel_time = route_data["travel_time_first_leg"]
        if driving_modality == "manual":
            required_driver_breaks = int(travel_time / LEN_DRIVING_STINT)
        elif driving_modality == "automatic":
            required_driver_breaks = 0
        else:
            raise NotImplementedError

        # assumption: max break number determines stops alone
        num_breaks = max(required_driver_breaks, consumed_battery_loads)
        if required_driver_breaks > consumed_battery_loads:
            stint_duration = travel_time % LEN_DRIVING_STINT
            percentage_travelled = (travel_time - stint_duration) / travel_time
            consumed_energy_stint = (1 - percentage_travelled) * energy_consumption_first_leg
        else:
            consumed_energy_stint = energy_consumption_first_leg % adjusted_battery_capacity
            percentage_travelled = (energy_consumption_first_leg - consumed_energy_stint) / energy_consumption_first_leg if energy_consumption_first_leg != 0 else 0
            stint_duration = (1 - percentage_travelled) * travel_time

        # add taken breaks to charging stops list
        if num_breaks > 0:
            energy_charged = percentage_travelled * energy_consumption_first_leg
            charging_duration = energy_charged / self.charging_power * 3600
            break_time = get_required_total_break_time_fn(num_breaks)
            if driving_modality == "manual":
                idle_time = max(break_time, charging_duration)
            else:
                idle_time = charging_duration
            route_charging_stops.append({
                "break_type": "before_highway",
                "energy_charged": energy_charged,
                "num_breaks_taken": num_breaks,
                "charging_duration": charging_duration,
                "stop_duration": idle_time,
            })
        else:
            idle_time = 0

        # calculate on-highway charging points
        current_travel_time = travel_time + idle_time
        remaining_energy = self.truck_battery_capacity - consumed_energy_stint
        remaining_distance_to_destination = route_data["len_last_leg"] + sum(edge[5] for edge in route_edges)
        remaining_travel_time_to_destination = route_data["travel_time_last_leg"] + sum(edge[2] for edge in route_edges)
        remaining_consumption_to_destination = (
            route_data[f"ec_last_leg_{loading_modality}_kwh"]
            + sum(edge[energy_index] for edge in route_edges)
        )

        for edge in route_edges:
            osm_id = edge[0]
            hub_id = edge[1]
            travel_time = edge[2]
            energy_cost = edge[energy_index]
            # Check for violations *before* updating state
            energy_violation = (remaining_energy - energy_cost) <= 0
            stint_violation = (driving_modality == "manual" and stint_duration + travel_time >= LEN_DRIVING_STINT)

            if energy_violation or stint_violation:
                # Calculate charging and break requirements
                energy_consumed = self.truck_battery_capacity - remaining_energy
                charging_duration = (energy_consumed / self.charging_power) * 3600
                break_duration = get_break_duration_fn(int(num_breaks))

                if driving_modality == "manual":
                    stop_duration = max(charging_duration, break_duration)
                else:
                    stop_duration = charging_duration
                departure_time = current_travel_time + stop_duration

                if energy_violation:
                    break_type = "charging required"
                if stint_violation:
                    break_type = "break required"

                route_charging_stops.append({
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
                })

                # Reset state: start fresh from the current node after the stop
                remaining_energy = self.truck_battery_capacity - energy_cost
                current_travel_time = departure_time + travel_time
                stint_duration = travel_time
                num_breaks += 1
            else:
                # Normal driving: update counters
                remaining_energy -= energy_cost
                stint_duration += travel_time
                current_travel_time += travel_time
            remaining_distance_to_destination -= edge[5]
            remaining_travel_time_to_destination -= edge[2]
            remaining_consumption_to_destination -= edge[energy_index]

        # determine charging stops after leaving the highway
        # get energy consumption after last highway stop
        energy_consumption_last_leg = route_data[f"ec_last_leg_{loading_modality}_kwh"]
        travel_time_last_leg = route_data["travel_time_last_leg"]
        consumption_until_highway_exit = self.truck_battery_capacity - remaining_energy
        energy_consumption_after = energy_consumption_last_leg + consumption_until_highway_exit
        # simplifying assumption: after leaving the highway, trucks are always charged from DOD% SoC to 100% SoC
        consumed_battery_loads_after = int(energy_consumption_after / adjusted_battery_capacity)

        # get number of required driver breaks after the last stop on the highway
        travel_time_after_last_highway_stop = stint_duration + travel_time_last_leg
        if driving_modality == "manual":
            required_driver_breaks_after = int(travel_time_after_last_highway_stop / LEN_DRIVING_STINT)
        elif driving_modality == "automatic":
            required_driver_breaks_after = 0
        else:
            raise NotImplementedError

        # assumption: max break number determines stops alone
        num_breaks_after = max(required_driver_breaks_after, consumed_battery_loads_after)
        if required_driver_breaks_after > consumed_battery_loads_after:
            # get the travel time after the last stop on the last leg
            travel_time_after_last_stop = travel_time_after_last_highway_stop % LEN_DRIVING_STINT
            percentage_after_last_stop = travel_time_after_last_stop / travel_time_after_last_highway_stop
            # get the energy that is consumed between the last highway stop and the last overall charging stop
            energy_charged_after = (1 - percentage_after_last_stop) * energy_consumption_after
        else:
            energy_charged_after = num_breaks_after * adjusted_battery_capacity

        break_duration_after = 0
        for break_after in range(num_breaks_after):
            break_duration_after += get_break_duration_fn(num_breaks)
            num_breaks += 1

        if num_breaks_after > 0:
            charging_duration_after = energy_charged_after / self.charging_power * 3600
            if driving_modality == "manual":
                idle_time = max(charging_duration_after, break_duration_after)
            else:
                idle_time = charging_duration_after
            route_charging_stops.append({
                "break_type": "after_highway",
                "energy_charged": energy_charged_after,
                "num_breaks_taken": num_breaks_after,
                "charging_duration": charging_duration_after,
                "stop_duration": idle_time,
            })
            total_travel_time = current_travel_time + idle_time + travel_time_last_leg
        else:
            total_travel_time = current_travel_time + travel_time_last_leg

        # return None if no charging stops are required
        if len(route_charging_stops) == 0:
            route_charging_stops = None

        return {"stops": route_charging_stops, "travel_time": total_travel_time}




if __name__ == "__main__":
    scn_data = get_scenario_data("s-t01")
    sg = SwapGenerator(scn_data)
    swap_hubs = sg.calc_swap_hubs()
