from eathlete.filepaths_config import CACHE
from eathlete.preprocessing.config import GEODETIC_SYSTEM, CONTROL_NODE, HUB_SOC_BUFFER
from eathlete.preprocessing.parser.parser_01_nuts_geodata import read_in_01_nuts_geodata
from eathlete.preprocessing.charging_network.highway_network import HighwayNetworkGenerator
from eathlete.utils.access import get_osmnx_graph, get_network_data, get_location_config_data
from eathlete.utils.store import save_graph_to_file
from eathlete.utils.parameterization import calc_edge_energy_consumption, get_truck_weights
from eathlete.utils.network import filter_graph_by_way_types
from eathlete.utils.schemas import NetworkData

import pickle
from itertools import combinations

import numpy as np
import pandas as pd
import networkx as nx
import osmnx as ox
from shapely import LineString, Point
from shapely.ops import transform
from pyproj import Transformer
from pathlib import Path
from joblib import Memory

cache = Memory(location=Path(CACHE, "network_preprocessing"), verbose=1)


def _unwrap_joblib_call_result(result):
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        return result[0]
    return result


@cache.cache
def map_hubs_to_graph(location_config_id: str):
    """
    Match hubs to motorway nodes, preferring junctions and excluding motorway links.

    Each retained hub must be within 2 km of the matched edge and reachable in both directions from the control node. The mapping is cached and saved.

    :param location_config_id: ID of the location configuration containing the candidate hubs.
    :return: Dictionary mapping hub IDs to highway node IDs.
    """
    location_config = get_location_config_data(location_config_id)
    highway_network = get_osmnx_graph(location_config.paths["highway_network"], keep="strongly_connected")

    # prepare the data
    hub_locations = location_config.hub_locations
    hub_ids = np.array(list(hub_locations.keys()))
    x_coords = np.array([hub_locations[k].x for k in hub_ids])
    y_coords = np.array([hub_locations[k].y for k in hub_ids])
    nearest_edges_graph = filter_graph_by_way_types(highway_network.copy(), ["motorway"])

    # get nearest nodes
    nodes = ox.nearest_edges(nearest_edges_graph, X=x_coords, Y=y_coords)
    node_dict = dict(zip(hub_ids, nodes))
    corresponding_node_list = []
    project = Transformer.from_crs(
        nearest_edges_graph.graph["crs"], "EPSG:3035", always_xy=True
    ).transform

    for hub in node_dict:
        u, v, key = node_dict[hub]
        edge_geometry = nearest_edges_graph[u][v][key].get("geometry")
        if edge_geometry is None:
            edge_geometry = LineString([
                (highway_network.nodes[u]["x"], highway_network.nodes[u]["y"]),
                (highway_network.nodes[v]["x"], highway_network.nodes[v]["y"]),
            ])
        edge_distance_m = transform(project, hub_locations[hub]).distance(
            transform(project, edge_geometry)
        )

        # take root node of nearest edge as corresponding point on the network
        # try to set a node as corresponding node that is classified as junction
        if highway_network.nodes[node_dict[hub][0]].get("highway", "False") == "motorway_junction":
            corresponding_node_id = node_dict[hub][0]
            junction_mapping = True
        elif highway_network.nodes[node_dict[hub][1]].get("highway", "False") == "motorway_junction":
            corresponding_node_id = node_dict[hub][1]
            junction_mapping = True
        else:  # fallback if both nodes are not classified as junction
            corresponding_node_id = node_dict[hub][0]
            junction_mapping = False

        node_data = highway_network.nodes[node_dict[hub][0]]
        coords = Point(node_data["x"], node_data["y"])
        corresponding_node_list.append({"hub_id": hub,
                                        "hub_coords": hub_locations[hub],
                                        "corresponding_node_id": corresponding_node_id,
                                        "corresponding_node_coords": coords,
                                        "edge_distance_m": edge_distance_m,
                                        "junction_mapping": junction_mapping})

    nearest_nodes_df = pd.DataFrame(corresponding_node_list)
    # ensure that all hubs can be accessed and left on the highway network assigned
    reachable_from_control = nx.descendants(highway_network, CONTROL_NODE) | {CONTROL_NODE}
    can_reach_control = nx.ancestors(highway_network, CONTROL_NODE) | {CONTROL_NODE}
    nearest_nodes_df["hub_access_possible"] = nearest_nodes_df["corresponding_node_id"].isin(
        reachable_from_control
    )
    nearest_nodes_df["hub_exit_possible"] = nearest_nodes_df["corresponding_node_id"].isin(
        can_reach_control
    )

    # remove non-accessible hubs (most through missing turning possibilities on borders)
    hub_locations_mapping = nearest_nodes_df[
        nearest_nodes_df[["hub_access_possible", "hub_exit_possible"]].all(axis=1)]
    # Exclude hubs at least 2 km from a surviving motorway edge, often near removed sections.
    hub_locations_mapping = hub_locations_mapping[hub_locations_mapping["edge_distance_m"] < 2000]

    valid_hub_locations_names = list(hub_locations_mapping["hub_id"])
    removed_hubs = list(set(hub_ids) - set(valid_hub_locations_names))
    print("Removed the following hub candidates due to validity issues:", removed_hubs)

    node_mapping_dict = dict(zip(hub_locations_mapping["hub_id"], hub_locations_mapping["corresponding_node_id"]))

    with open(location_config.paths["hub_node_mapping"], "wb") as f:
        pickle.dump(node_mapping_dict, f)

    return node_mapping_dict


@cache.cache
def get_hub2hub_routing_table(location_config_id: str):
    """
    Find the fastest route for each ordered pair of hubs and omit unreachable pairs. Results are cached.

    :param location_config_id: ID of the location configuration containing the hubs.
    :return: DataFrame of routes with node paths, lengths, and travel times.
    """
    print(f"Generating a new hub2hub routing table for location_config {location_config_id}")
    location_config = get_location_config_data(location_config_id)
    highway_network = get_osmnx_graph(location_config.paths["highway_network"], keep="strongly_connected")

    # compute one shortest path tree per origin hub instead of one query per OD pair
    node_mapping_dict = pickle.load(open(location_config.paths["hub_node_mapping"], "rb"))
    hub_items = list(node_mapping_dict.items())
    routing_rows = []
    infeasible_route_count = 0

    for origin_id, origin_node in hub_items:
        route_travel_times, shortest_paths = nx.single_source_dijkstra(
            highway_network,
            source=origin_node,
            weight="travel_time",
        )

        for destination_id, destination_node in hub_items:
            if origin_id == destination_id:
                continue

            route = shortest_paths.get(destination_node)
            if route is None or len(route) <= 1:
                infeasible_route_count += 1
                continue

            edges = zip(route[:-1], route[1:])
            length = sum(highway_network[u][v][0]["length"] for u, v in edges)
            routing_rows.append({
                "origin_id": origin_id,
                "destination_id": destination_id,
                "origin_node": origin_node,
                "destination_node": destination_node,
                "route": route,
                "length": length,
                "travel_time": route_travel_times[destination_node],
            })

    routing_table = pd.DataFrame(routing_rows)

    # debug info
    print(f"Total routes without feasible path: {infeasible_route_count}")

    return routing_table


@cache.cache
def generate_hub_network_edges(location_config_id: str):
    """
    Simplify the routing table by selecting routes in travel-time order and removing longer paths that contain a selected path as an ordered subsequence.

    :param location_config_id: ID of the location configuration containing the hubs.
    :return: DataFrame of retained directed hub edges.
    """
    hub2hub_routing_table = get_hub2hub_routing_table(location_config_id)
    sorted_routes = hub2hub_routing_table.sort_values(by="travel_time").reset_index(drop=True)
    hub_nodes = set(sorted_routes["origin_node"]) | set(sorted_routes["destination_node"])

    routes_by_hub_pair = {}
    for route_index, route in enumerate(sorted_routes["route"]):
        route_hubs = [node for node in route if node in hub_nodes]
        for start_node, end_node in combinations(route_hubs, 2):
            pair = (int(start_node), int(end_node))
            routes_by_hub_pair.setdefault(pair, []).append(route_index)

    remaining_route_indices = set(sorted_routes.index)
    selected_route_indices = []
    for route_index, route in sorted_routes.iterrows():
        if route_index not in remaining_route_indices:
            continue

        selected_route_indices.append(route_index)
        pair = (int(route["origin_node"]), int(route["destination_node"]))
        remaining_route_indices.difference_update(routes_by_hub_pair.get(pair, ()))
        remaining_route_indices.discard(route_index)

    edges_df = sorted_routes.iloc[selected_route_indices].reset_index(drop=True)

    print(f"Hub network edge calculation complete: selected {len(edges_df)} edges.")

    return edges_df


class HubNetworkGenerator:
    """
    Build a directed network of hubs with route distances, travel times, and energy consumption.

    :param network_data: Network metadata, location configuration, and output paths.
    """
    def __init__(self, network_data: NetworkData):
        self.network_data = network_data
        self.location_config = network_data.location_config
        try:
            self.highway_network = get_osmnx_graph(self.location_config.paths['highway_network'])
            self.motorway_network = get_osmnx_graph(self.location_config.paths['motorway_network'],
                                                    keep="weakly_connected")
            print(f"Found a preprocessed highway network graph for region {self.location_config.location_code}. "
                  f"ATTENTION: for changes in preprocessing parameters to become effective, the file has to be deleted")

        except FileNotFoundError:
            print(f"Could not find a preprocessed highway network graph for region {self.location_config.location_code}. "
                  f"Started preprocessing of the highway data for hub network generation ")
            hng = HighwayNetworkGenerator(nuts_str=self.location_config.location_code)
            self.highway_network, self.motorway_network = hng.preprocess()

        nuts_data = read_in_01_nuts_geodata(self.network_data.nuts_version)
        self.nuts3_data = nuts_data[(nuts_data["nuts_level"] == 3)
                                    & (nuts_data["country_code"] == self.location_config.location_code)]
        self.location_geometry = nuts_data[nuts_data["nuts_code"] == self.location_config.location_code]["geometry"]
        # define placeholders
        self.node_mapping_dict = {}
        self.edges_df = pd.DataFrame()
        self.hub_network_graph = None

    def generate_hub_network_graph(self, use_cached_data: bool = True):
        """
        Build the hub network from highway routes and hub metadata, then save the graph and its HTML view.

        :param use_cached_data: Whether to reuse cached hub mappings, routes, and edges.
        :return: Completed NetworkX MultiDiGraph.
        """
        # generate and save the hub graph
        if use_cached_data:
            self.node_mapping_dict = map_hubs_to_graph(self.network_data.location_config.hlc_id)
            self.edges_df = generate_hub_network_edges(self.network_data.location_config.hlc_id)
            # hub2hub routing included here
        else:
            self.node_mapping_dict = _unwrap_joblib_call_result(
                map_hubs_to_graph.call(self.network_data.location_config.hlc_id)
            )
            _unwrap_joblib_call_result(
                get_hub2hub_routing_table.call(self.network_data.location_config.hlc_id)
            )
            self.edges_df = _unwrap_joblib_call_result(
                generate_hub_network_edges.call(self.network_data.location_config.hlc_id)
            )

        self.hub_network_graph = self._build_graph()
        save_graph_to_file(self.hub_network_graph, self.network_data.paths["hub_network_dir"],
                           filename="hub_network", generate_html=True, generate_geojson=True,
                           include_nodes_in_html=True)

        # store a geojson containing the NUTS regions for dashboard
        nuts_gdf_geojson = self.nuts3_data.copy().drop(columns=['country_code', "nuts_level", "centroid_coords"])
        storage_path = Path(self.network_data.paths["hub_network_dir"], "nuts_regions.geojson")
        nuts_gdf_geojson.to_file(storage_path, driver="GeoJSON")

        return self.hub_network_graph

    def _build_graph(self):
        """
        Generate a networkx graph from the edges table and the hub locations

        :return: nx.MultiDiGraph
        """
        G = nx.MultiDiGraph()
        # add each hub as node
        for hub in self.node_mapping_dict.keys():  # use only locations with a valid corresponding node
            osm_node_id = self.node_mapping_dict[hub]
            G.add_node(osm_node_id,
                       x=self.highway_network.nodes[osm_node_id]["x"],
                       y=self.highway_network.nodes[osm_node_id]["y"],
                       elevation=self.highway_network.nodes[osm_node_id]["elevation"],
                       hub_id=hub,
                       name=self.network_data.names[hub],
                       grid_connection_power=self.network_data.grid_connection_power[hub],
                       num_charging_points=self.network_data.num_plugs[hub],
                       num_truck_parking_spaces=self.network_data.num_parking_spaces[hub],
                       related_hub=self.network_data.related_facilities[hub]
                       )

        weights = get_truck_weights(self.network_data.nuts_version)
        for edge in self.edges_df.index:
            origin_id = self.edges_df.at[edge, "origin_node"]
            destination_id = self.edges_df.at[edge, "destination_node"]
            geometry = LineString([(G.nodes[origin_id]["x"], G.nodes[origin_id]["y"]),
                                   (G.nodes[destination_id]["x"], G.nodes[destination_id]["y"])])
            length = self.edges_df.at[edge, "length"]  # [m]

            # calculate energy consumption: average consumption on plain streets plus elevation consumption
            elevation_diff = G.nodes[destination_id]["elevation"] - G.nodes[origin_id]["elevation"]
            energy_consumption_loaded = calc_edge_energy_consumption(length, elevation_diff,
                                                                     weights["loaded_truck_weight"])
            energy_consumption_unloaded = calc_edge_energy_consumption(length, elevation_diff,
                                                                       weights["tractor_weight"])

            # min battery capacity of network config is upper bound for energy consumption on edges
            # add a SoC buffer to avoid infeasible route due too small numeric deviations later
            eff_max_link_consumption = float(self.network_data.min_battery_capacity) * (1 - HUB_SOC_BUFFER)

            if energy_consumption_loaded < eff_max_link_consumption:
                G.add_edge(origin_id,
                           destination_id,
                           f"{origin_id}-{destination_id}",
                           geometry=geometry,
                           length=int(length),
                           travel_time=int(self.edges_df.at[edge, "travel_time"]),
                           energy_consumption_loaded=energy_consumption_loaded,
                           energy_consumption_unloaded=energy_consumption_unloaded,
                           )
            else:
                print(f"Did not add edge from {origin_id} to {destination_id} to the hub graph due too high energy "
                      f"consumption on this edge ({energy_consumption_loaded} kWh)")

        # ensure that the graph is still strongly connected
        if not nx.is_strongly_connected(G):
            raise ValueError("Resulting graph is not strongly connected, use a higher min_battery_capacity value")

        # assign coordinate reference system (CRS) for saving
        G.graph["crs"] = GEODETIC_SYSTEM
        # mark graph for later sanity checking
        G.graph["network_type"] = "hub_network"

        return G


if __name__ == "__main__":
    nw_data = get_network_data(network_id="n-002")
    hng = HubNetworkGenerator(nw_data)
    hub_network_graph = hng.generate_hub_network_graph(use_cached_data=True)
    # Regional-leg generation is retained for legacy/manual use, but no longer
    # participates in the fleet-simulation preprocessing pipeline.
