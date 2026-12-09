from eathlete.filepaths_config import CACHE
from eathlete.preprocessing.parser.parser_01_nuts_geodata import read_in_01_nuts_geodata
from eathlete.utils.access import get_osmnx_graph, get_network_data
from eathlete.utils.sql import push_df_to_db, query_df_from_db, run_sql_statement, db_transaction
from eathlete.utils.parameterization import get_truck_weights, calc_edge_energy_consumption

import pandas as pd
import networkx as nx
import osmnx as ox
import numpy as np

from itertools import permutations
from pathlib import Path
from joblib import Memory

ox.settings.elevation_url_template = "https://api.opentopodata.org/v1/aster30m?locations={locations}"
ox.settings.cache_folder = Path(CACHE, "osmnx")
cache = Memory(location=Path(CACHE, "network_preprocessing"), verbose=1)


def get_subroute(route: list, split_node: int, part: str) -> list:
    try:
        idx = route.index(split_node)
        if part == 'before':
            return route[:idx + 1]  # Include the node at the end
        elif part == 'after':
            return route[idx:]  # Include the node at the start
        else:
            raise NotImplementedError
    except (ValueError, TypeError):
        return []


def _select_route_edge(network, u, v):
    edge_options = network[u][v].values()
    return min(edge_options, key=lambda edge: edge.get("travel_time", edge.get("length", float("inf"))))


@cache.cache
def get_node_elevations(graph_path, node_ids, keep="strongly_connected"):
    graph = get_osmnx_graph(graph_path, keep=keep)
    node_ids = set(node_ids)
    existing_node_ids = node_ids & set(graph.nodes)
    if not existing_node_ids:
        return {}

    elevation_graph = graph.subgraph(existing_node_ids).copy()
    missing_elevation = [
        node
        for node, data in elevation_graph.nodes(data=True)
        if "elevation" not in data or pd.isna(data["elevation"])
    ]
    if missing_elevation:
        elevation_graph = ox.add_node_elevations_google(
            elevation_graph,
            batch_size=100,
            pause=1,
        )

    return nx.get_node_attributes(elevation_graph, "elevation")


def get_route_stats_multi(route_nodes, network, attributes):
    if not route_nodes or len(route_nodes) < 1:
        return {attribute: np.nan for attribute in attributes}
    if len(route_nodes) == 1:
        return {attribute: 0 for attribute in attributes}

    totals = dict.fromkeys(attributes, 0)
    for u, v in zip(route_nodes[:-1], route_nodes[1:]):
        edge_data = _select_route_edge(network, u, v)
        for attribute in attributes:
            totals[attribute] += edge_data[attribute]
    return totals


class ConventionalRoutesGenerator:
    """
    includes generation of regional legs of hub network
    """
    def __init__(self, network_id):
        self.network_data = get_network_data(network_id)
        self.location_code = self.network_data.location_config.location_code
        self.highway_graph = get_osmnx_graph(self.network_data.location_config.paths["complete_highway_network"],
                                             keep="strongly_connected")
        self.hub_graph = get_osmnx_graph(self.network_data.paths["hub_network"])

    @staticmethod
    def _calc_routes_from_origin(graph, origin_node, destination_nodes: pd.Series) -> list[list | None]:
        _, shortest_paths = nx.single_source_dijkstra(
            graph,
            source=origin_node,
            weight="travel_time",
        )
        return [shortest_paths.get(destination_node) for destination_node in destination_nodes]

    def _store_regional_leg_table(self, charging_options: pd.DataFrame, *, connection=None):
        # store regional leg data
        regional_leg_table = charging_options[["loading_region", "unloading_region", "origin_hub_id",
                                               "destination_hub_id", "loading_coords", "unloading_coords",
                                               'len_first_leg', 'len_last_leg', 'travel_time_first_leg',
                                               'travel_time_last_leg', "ec_first_leg_loaded_kwh",
                                               "ec_last_leg_loaded_kwh", "ec_first_leg_unloaded_kwh",
                                               "ec_last_leg_unloaded_kwh", "network_id"]]

        legs = []
        for leg, origin, destination, region_coords, leg_type in [
            ("first", "loading_region", "origin_hub_id", "loading_coords", "inbound"),
            ("last", "destination_hub_id", "unloading_region", "unloading_coords", "outbound"),
        ]:
            columns = {
                origin: "origin_id",
                destination: "destination_id",
                region_coords: "region_coords",
                f"len_{leg}_leg": "len_leg",
                f"travel_time_{leg}_leg": "travel_time",
                f"ec_{leg}_leg_loaded_kwh": "ec_loaded",
                f"ec_{leg}_leg_unloaded_kwh": "ec_unloaded",
                "network_id": "network_id",
            }
            legs.append(
                regional_leg_table[list(columns)]
                .rename(columns=columns)
                .assign(direction=leg_type)
            )

        regional_leg_table = (
            pd.concat(legs, ignore_index=True)
            .dropna(subset=["origin_id", "destination_id"])
            .drop_duplicates(subset=["network_id", "origin_id", "destination_id"])
            .reset_index(drop=True)
        )

        regional_leg_table = regional_leg_table[[
                                "origin_id", "destination_id", "len_leg", "travel_time",
                                "ec_loaded", "ec_unloaded", "network_id", "region_coords", "direction"
                             ]].round(2)

        with db_transaction(connection) as connection:
            run_sql_statement("del_network_regional_legs",
                              params={"network_id": self.network_data.network_id}, connection=connection)
            push_df_to_db("push_regional_legs", regional_leg_table, connection=connection)


    def generate_routes(self):
        """Generate the conventional route table."""
        nuts_regions = read_in_01_nuts_geodata(reference_year=self.network_data.nuts_version, return_type="df")

        # get NUTS3 regions from the specified location
        relevant_regions = nuts_regions[(nuts_regions["nuts_level"] == 3) &
                                        (nuts_regions["country_code"] == self.location_code)]
        relevant_regions = relevant_regions["nuts_code"].tolist()
        connections = pd.DataFrame(permutations(relevant_regions, 2), columns=["loading_region", "unloading_region"])
        # map loading and unloading coords
        nuts_regions = nuts_regions.set_index("nuts_code")
        connections["loading_coords"] = connections["loading_region"].map(nuts_regions["centroid_coords"])
        connections["unloading_coords"] = connections["unloading_region"].map(nuts_regions["centroid_coords"])
        relevant_region_data = nuts_regions.loc[relevant_regions]
        centroid_nodes = ox.distance.nearest_nodes(
            self.highway_graph,
            X=[point.x for point in relevant_region_data["centroid_coords"]],
            Y=[point.y for point in relevant_region_data["centroid_coords"]],
        )
        centroid_node_mapping = dict(zip(relevant_regions, centroid_nodes))
        connections["loading_osm_id"] = connections["loading_region"].map(centroid_node_mapping)
        connections["unloading_osm_id"] = connections["unloading_region"].map(centroid_node_mapping)
        # add IDs and version information to entries
        connections["location_code"] = self.location_code
        connections["nuts_version"] = self.network_data.nuts_version
        connections["route_id"] = f"DE-{self.network_data.nuts_version}-" + (connections.index + 1).astype(str).str.zfill(6)

        routes = connections[[
            'route_id',
            'loading_region',
            'unloading_region',
            'loading_coords',
            'unloading_coords',
            'nuts_version',
            'location_code',
            'loading_osm_id',
            'unloading_osm_id',
        ]]

        with db_transaction() as connection:
            run_sql_statement(
                "del_location_complete_routes",
                params={"nuts_version": self.network_data.nuts_version, "location_code": self.location_code}, connection=connection,
            )

            num_routes = len(routes)
            num_origins = routes["loading_osm_id"].nunique()
            print(f"Starting routing for {num_routes} connections from {num_origins} origin nodes...")

            processed_routes = 0
            for origin_idx, (origin_node, origin_routes) in enumerate(routes.groupby("loading_osm_id", sort=False), start=1):
                percent = (processed_routes / num_routes) * 100
                print(f"Processing origin {origin_idx}/{num_origins} [{percent:.1f}% complete]...")

                batch = origin_routes.copy()
                batch["route_nodes"] = self._calc_routes_from_origin(
                    self.highway_graph,
                    origin_node,
                    batch["unloading_osm_id"],
                )

                # ensure that all routes can be processed
                if batch["route_nodes"].isna().any():
                    failed_routes = batch.loc[batch["route_nodes"].isna(), "route_id"].tolist()
                    raise ValueError("Could not generate routes for the following route IDs: ", failed_routes)

                # push batch to db
                push_df_to_db("push_complete_routes", batch, connection=connection)
                processed_routes += len(batch)


    def calc_charging_options(self):
        """Compute route charging options for the configured scenarios."""
        charging_options = query_df_from_db("query_complete_routes",
                                            cols=["route_id", "route_nodes", "loading_region", "unloading_region",
                                                  'loading_osm_id', 'unloading_osm_id', "loading_coords",
                                                  "unloading_coords"],
                                            geom_cols=["loading_coords", "unloading_coords"],
                                            cache_result=False,
                                            params={"nuts_version": self.network_data.nuts_version,
                                                    "location_code": self.location_code})
        # generate routes if missing
        if len(charging_options) == 0:
            self.generate_routes()
            charging_options = query_df_from_db(
                "query_complete_routes",
                cols=[
                    "route_id", "route_nodes", "loading_region", "unloading_region",
                    "loading_osm_id", "unloading_osm_id",
                ],
                cache_result=False,
                params={"nuts_version": self.network_data.nuts_version, "location_code": self.location_code},
            )

        charger_nodes = set(self.hub_graph.nodes)

        # identify en-route chargers
        charging_options['chargers_on_route'] = [
            [node for node in route if node in charger_nodes]
            for route in charging_options['route_nodes']
        ]

        # identify first and last charger to calculate subroute properties before and after first/last charger
        charging_options['first_charger_on_route'] = charging_options["chargers_on_route"].str[0]
        charging_options['last_charger_on_route'] = charging_options["chargers_on_route"].str[-1]

        hub_id_by_osm_node = nx.get_node_attributes(self.hub_graph, "hub_id")
        charging_options["origin_osm_id"] = charging_options["first_charger_on_route"]
        charging_options["destination_osm_id"] = charging_options["last_charger_on_route"]
        charging_options["origin_hub_id"] = charging_options["origin_osm_id"].map(hub_id_by_osm_node)
        charging_options["destination_hub_id"] = charging_options["destination_osm_id"].map(hub_id_by_osm_node)

        # identify routes without a highway charging option
        mask = (charging_options['first_charger_on_route'].notna()) & \
               (charging_options['last_charger_on_route'].notna())

        # overwrite chargers on route with a hub_graph-based selection to avoid errors later
        charging_options['chargers_on_route'] = None
        if mask.any():
            valid_routes = charging_options.loc[
                mask,
                ['first_charger_on_route', 'last_charger_on_route'],
            ]
            paths = pd.Series(index=valid_routes.index, dtype=object)
            for origin_node, origin_routes in valid_routes.groupby('first_charger_on_route', sort=False):
                paths.loc[origin_routes.index] = self._calc_routes_from_origin(
                    self.hub_graph,
                    origin_node,
                    origin_routes['last_charger_on_route'],
                )
            # retrieve the data
            charging_options.loc[mask, 'chargers_on_route'] = paths
            main_leg_stats = [
                get_route_stats_multi(
                    p,
                    self.hub_graph,
                    ('length', 'travel_time', 'energy_consumption_loaded', 'energy_consumption_unloaded')
                )
                for p in paths
            ]
            charging_options.loc[mask, 'len_main_leg'] = [stats['length'] for stats in main_leg_stats]
            charging_options.loc[mask, 'travel_time_main_leg'] = [stats['travel_time'] for stats in main_leg_stats]
            charging_options.loc[mask, 'ec_main_leg_loaded_kwh'] = [
                stats['energy_consumption_loaded'] for stats in main_leg_stats
            ]
            charging_options.loc[mask, 'ec_main_leg_unloaded_kwh'] = [
                stats['energy_consumption_unloaded'] for stats in main_leg_stats
            ]

        # get elevation information for relevant nodes
        elevation_nodes = pd.concat([
            charging_options['first_charger_on_route'],
            charging_options['last_charger_on_route'],
            charging_options["loading_osm_id"],
            charging_options["unloading_osm_id"]
        ]).dropna()
        elevation_nodes = tuple(sorted({int(x) for x in elevation_nodes}))
        elevation_dict = get_node_elevations(
            self.network_data.location_config.paths["complete_highway_network"],
            elevation_nodes,
        )

        # add elevation information to the table
        charging_options['loading_elevation'] = charging_options['loading_osm_id'].astype('Int64').map(elevation_dict)
        charging_options['unloading_elevation'] = charging_options['unloading_osm_id'].astype('Int64').map(elevation_dict)
        charging_options['first_charger_elevation'] = charging_options['first_charger_on_route'].astype('Int64').map(elevation_dict)
        charging_options['last_charger_elevation'] = charging_options['last_charger_on_route'].astype('Int64').map(elevation_dict)

        charging_options['route_to_first_charger'] = [
            get_subroute(route, charger, 'before')
            for route, charger in zip(charging_options['route_nodes'], charging_options['first_charger_on_route'])
        ]
        charging_options['route_from_last_charger'] = [
            get_subroute(route, charger, 'after')
            for route, charger in zip(charging_options['route_nodes'], charging_options['last_charger_on_route'])
        ]

        first_leg_stats = [
            get_route_stats_multi(route, self.highway_graph, ('length', 'travel_time'))
            for route in charging_options['route_to_first_charger']
        ]
        last_leg_stats = [
            get_route_stats_multi(route, self.highway_graph, ('length', 'travel_time'))
            for route in charging_options['route_from_last_charger']
        ]
        direct_route_indices = charging_options.index[~mask]
        route_stats = [
            get_route_stats_multi(route, self.highway_graph, ('length', 'travel_time'))
            for route in charging_options.loc[direct_route_indices, 'route_nodes']
        ]

        charging_options['len_first_leg'] = [stats['length'] for stats in first_leg_stats]
        charging_options['len_last_leg'] = [stats['length'] for stats in last_leg_stats]
        charging_options['len_route'] = np.nan
        charging_options.loc[direct_route_indices, 'len_route'] = [stats['length'] for stats in route_stats]

        charging_options['travel_time_first_leg'] = [stats['travel_time'] for stats in first_leg_stats]
        charging_options['travel_time_last_leg'] = [stats['travel_time'] for stats in last_leg_stats]
        charging_options['travel_time_route'] = np.nan
        charging_options.loc[direct_route_indices, 'travel_time_route'] = [
            stats['travel_time'] for stats in route_stats
        ]

        charging_options['elevation_diff_first_leg'] = charging_options['first_charger_elevation'] - charging_options['loading_elevation']
        charging_options['elevation_diff_last_leg'] = charging_options['unloading_elevation'] - charging_options['last_charger_elevation']
        charging_options['elevation_diff_total'] = charging_options['unloading_elevation'] - charging_options['loading_elevation']

        # add energy consumption information
        loaded_truck_weight = get_truck_weights(reference_year=self.network_data.nuts_version)["loaded_truck_weight"]
        unloaded_truck_weight = get_truck_weights(reference_year=self.network_data.nuts_version)["tractor_weight"]
        # vectorize utils function
        v_calc_energy = np.vectorize(calc_edge_energy_consumption, otypes=[float])
        # calc the columns
        charging_options["ec_first_leg_loaded_kwh"] = (
            v_calc_energy(charging_options['len_first_leg'], charging_options['elevation_diff_first_leg'], loaded_truck_weight))
        charging_options["ec_first_leg_unloaded_kwh"] = (
            v_calc_energy(charging_options['len_first_leg'], charging_options['elevation_diff_first_leg'], unloaded_truck_weight))
        charging_options["ec_last_leg_loaded_kwh"] = (
            v_calc_energy(charging_options['len_last_leg'], charging_options['elevation_diff_last_leg'], loaded_truck_weight))
        charging_options["ec_last_leg_unloaded_kwh"] = (
            v_calc_energy(charging_options['len_last_leg'], charging_options['elevation_diff_last_leg'], unloaded_truck_weight))
        charging_options["ec_total_loaded_kwh"] = (
            v_calc_energy(charging_options['len_route'], charging_options['elevation_diff_total'], loaded_truck_weight))
        charging_options["ec_total_unloaded_kwh"] = (
            v_calc_energy(charging_options['len_route'], charging_options['elevation_diff_total'], unloaded_truck_weight))

        # overwrite values if routes are (partly) based on the hub graph
        charging_options.loc[mask, 'len_route'] = (charging_options.loc[mask, 'len_first_leg'] +
                                                   charging_options.loc[mask, 'len_main_leg'] +
                                                   charging_options.loc[mask, 'len_last_leg'])
        charging_options.loc[mask, 'travel_time_route'] = (charging_options.loc[mask, 'travel_time_first_leg'] +
                                                           charging_options.loc[mask, 'travel_time_main_leg'] +
                                                           charging_options.loc[mask, 'travel_time_last_leg'])
        charging_options.loc[mask, 'ec_total_loaded_kwh'] = (charging_options.loc[mask, 'ec_first_leg_loaded_kwh'] +
                                                             charging_options.loc[mask, 'ec_main_leg_loaded_kwh'] +
                                                             charging_options.loc[mask, 'ec_last_leg_loaded_kwh'])
        charging_options.loc[mask, 'ec_total_unloaded_kwh'] = (charging_options.loc[mask, 'ec_first_leg_unloaded_kwh'] +
                                                               charging_options.loc[mask, 'ec_main_leg_unloaded_kwh'] +
                                                               charging_options.loc[mask, 'ec_last_leg_unloaded_kwh'])

        # add network_id
        charging_options["network_id"] = self.network_data.network_id

        # keep only relevant columns for the charging options table
        route_table = charging_options[[
            "route_id", "loading_region", "unloading_region", 'chargers_on_route',
            "origin_osm_id", "destination_osm_id", "origin_hub_id", "destination_hub_id",
            'len_main_leg', 'len_route', 'travel_time_main_leg', 'travel_time_route', "ec_main_leg_loaded_kwh",
            "ec_total_loaded_kwh", "ec_main_leg_unloaded_kwh", "ec_total_unloaded_kwh", "network_id"
        ]]

        # push to DB
        with db_transaction() as connection:
            self._store_regional_leg_table(charging_options, connection=connection)
            run_sql_statement("del_network_hub_based_routes",
                              params={"network_id": self.network_data.network_id}, connection=connection)
            push_df_to_db("push_hub_based_routes", route_table, connection=connection)


if __name__ == "__main__":
    n_id = "n-002"
    crg = ConventionalRoutesGenerator(network_id=n_id)
    #crg.generate_routes()
    crg.calc_charging_options()
