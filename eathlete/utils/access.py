from shapely import Point, LineString

from eathlete.preprocessing.parser.parser_01_nuts_geodata import read_in_01_nuts_geodata
from eathlete.utils.sql import query_df_from_db
from eathlete.utils.schemas import ScenarioData, NetworkData, LocationConfig
from eathlete.filepaths_config import (FLEET_SIMULATION_OUTPUT_DATA_DIR, HUB_NETWORK_DIR, FLEET_SIMULATION_INPUT_DATA_DIR,
                              HIGHWAY_DATA_DIR, HUB_LOCATION_CONFIG_DIR, CACHE, FLEET_SIMULATION_DIR)

import os
import sys
import pickle
import pandas as pd
import geopandas as gpd
import networkx as nx
import osmnx as ox
from isal import igzip
from xml.parsers import expat
from pathlib import Path
from datetime import datetime
from joblib import Memory
from functools import wraps


cache = Memory(location=Path(CACHE, "parsed_data"), verbose=1)


def cache_with_mtime(timeout=3600):
    """
    Cache results by function name, file path, and modification time. The decorated function takes its path as the first positional argument or as file_path.

    :param timeout: Cache lifetime in seconds. Defaults to one hour.
    :return: Decorator that caches the wrapped function's result.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Accept the path positionally or as file_path.
            file_path = args[0] if args else kwargs.get('file_path')

            if not file_path:
                # Calls without a path run directly.
                return func(*args, **kwargs)

            # Include the modification time so changed files get a new key.
            mtime = get_file_mtime(file_path)
            cache_key = f"{func.__name__}:{file_path}:{mtime}"

            cached_result = cache.get(cache_key)
            if cached_result is not None:
                print(f"[CACHE HIT] {func.__name__} for {Path(file_path).name}")
                return cached_result

            print(f"[CACHE MISS] {func.__name__} for {Path(file_path).name}")
            result = func(*args, **kwargs)
            cache.set(cache_key, result, timeout=timeout)
            return result

        return wrapper
    return decorator


@cache_with_mtime(timeout=3600)
def _read_cached(file_path: Path) -> pd.DataFrame:
    """
    Read Parquet using a cache keyed by file modification time.

    :param file_path: Path to the Parquet file.
    :return: DataFrame containing the file contents.
    :raises FileNotFoundError: If the file is missing.
    """
    return pd.read_parquet(file_path)


def get_scenario_data(scenario_id) -> ScenarioData:
    """
    Load a scenario's configuration, network, and artifact paths.

    :param scenario_id: Scenario ID to look up in the database.
    :return: ScenarioData with the simulation settings and runtime interval.
    """
    scenario_df = query_df_from_db(filename='scenario_config', cache_result=False)
    scenario_dict = scenario_df[scenario_df["scenario_id"] == scenario_id].to_dict(orient="records")[0]

    used_params = {"mode", "network_id", "truck_battery_capacity", "reference_year",
                   "start_date", "end_date", "scenario_type",
                   "opt_chargers", "opt_vehicles"}
    fleet_simulation_params = {k: v for k, v in scenario_dict.items() if k not in used_params}

    # Scenario dates define the half-open runtime interval [start_date, end_date).
    start_date = datetime.strptime(scenario_dict["start_date"], "%Y-%m-%d")
    end_date = datetime.strptime(scenario_dict["end_date"], "%Y-%m-%d")
    fleet_simulation_params["sim_timesteps"] = int((end_date - start_date).total_seconds())

    paths = {
        'input': Path(FLEET_SIMULATION_INPUT_DATA_DIR, f"{scenario_id}"),
        'output': Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, f"{scenario_id}"),
        'matsim_jar': Path(FLEET_SIMULATION_DIR, 'eathlete-matsim.jar'),
    }

    network_data = get_network_data(scenario_dict["network_id"])

    # Force the hub share to zero for conventional scenarios.
    if (scenario_dict["scenario_type"] == "manual") or (scenario_dict["scenario_type"] == "autonomous"):
        assert scenario_dict["share_hub_based"] == 0

    scenario_data = ScenarioData(
        scenario_id=scenario_id,
        mode=scenario_dict["mode"],
        network_id=scenario_dict["network_id"],
        network_data=network_data,
        reference_year=scenario_dict["reference_year"],
        include_transit_traffic=scenario_dict["include_transit_traffic"],
        share_hub_based=scenario_dict["share_hub_based"],
        truck_battery_capacity=scenario_dict["truck_battery_capacity"],
        charging_power=scenario_dict['charging_power_kw'],
        start_date=start_date,
        end_date=end_date,
        scenario_type=scenario_dict["scenario_type"],
        paths=paths,
        fleet_simulation_params=fleet_simulation_params,
        opt_params={
            "opt_chargers_factor": scenario_dict["opt_chargers"],
            "opt_vehicles_factor": scenario_dict["opt_vehicles"],
        }
    )

    return scenario_data


def get_network_data(network_id):
    """
    Load the configured network and its hub metadata.

    :param network_id: Network ID to look up in the database.
    :return: NetworkData with the location configuration and network paths.
    """
    if network_id.startswith("n-t"):
        is_test_network = True
    else:
        is_test_network = False

    network_df = query_df_from_db(filename="query_network_configs", cache_result=False)
    network_dict = network_df[network_df["network_id"] == network_id].to_dict(orient="records")[0]
    nuts_version = read_in_01_nuts_geodata(reference_year=network_dict["reference_year"], return_type="version")

    paths = {
        'hub_network_dir': Path(HUB_NETWORK_DIR, f"{network_id}"),
        'hub_network': Path(HUB_NETWORK_DIR, f"{network_id}", "hub_network.graphml"),
        'nuts_regions': Path(HUB_NETWORK_DIR, f"{network_id}", "nuts_regions.geojson"),
        'hub_config': Path(HUB_NETWORK_DIR, f"{network_id}", "network_config.pkl"),
        'matsim_input_network': Path(FLEET_SIMULATION_INPUT_DATA_DIR, "networks", f"{network_id}")
    }

    hub_config_data = pickle.load(open((paths['hub_config']), "rb"))
    num_plugs = {}
    num_parking_spaces = {}
    grid_connection_power = {}
    related_facilities = {}
    names = {}

    for hub in hub_config_data:
        num_plugs[hub["hub_id"]] = hub["num_plugs"]
        num_parking_spaces[hub["hub_id"]] = hub["num_parking_spaces"]
        grid_connection_power[hub["hub_id"]] = hub["grid_connection_power"]
        related_facilities[hub["hub_id"]] = hub["id_related_facility"]
        names[hub["hub_id"]] = hub["name"]

    location_config_data = get_location_config_data(network_dict["location_config_id"])

    network_data = NetworkData(
        network_id=network_id,
        nuts_version=nuts_version,
        min_battery_capacity=network_dict['min_battery_capacity_kwh'],  # upper bound for energy consumption on links
        location_config=location_config_data,
        is_test_network=is_test_network,
        paths=paths,
        num_plugs=num_plugs,
        num_parking_spaces=num_parking_spaces,
        grid_connection_power=grid_connection_power,
        related_facilities=related_facilities,
        names=names
    )

    return network_data


def get_location_config_data(location_config_id):
    """
    Load a location configuration and its hub data.

    :param location_config_id: ID of the location configuration.
    :return: LocationConfig with the country code, hub locations, and artifact paths.
    """
    location_config_df = query_df_from_db(filename="query_location_configs", cache_result=False)
    location_config_dict = location_config_df[location_config_df["location_config_id"]
                                              == location_config_id].to_dict(orient="records")[0]

    paths = {
        'location_config_data': Path(HUB_LOCATION_CONFIG_DIR, location_config_id, "location_config.pkl"),
        'complete_highway_network': Path(HIGHWAY_DATA_DIR, location_config_dict["location_code"], "complete_highway_network.graphml"),
        'highway_network': Path(HIGHWAY_DATA_DIR, location_config_dict["location_code"], "highway_network.graphml"),
        'motorway_network': Path(HIGHWAY_DATA_DIR, location_config_dict["location_code"], "motorway_network.graphml"),
        'hub_node_mapping': Path(HUB_LOCATION_CONFIG_DIR, location_config_id, "hub_node_mapping.pkl"),
    }

    hub_locations = pickle.load(open((paths['location_config_data']), "rb"))

    location_config_data = LocationConfig(
        hlc_id=location_config_id,
        location_code=location_config_dict["location_code"],
        hub_locations=hub_locations,
        paths=paths
    )

    return location_config_data


def stream_xml_events(scenario_id: str, file_path: Path | None = None):
    """
    Stream MATSim events from an XML file.

    :param scenario_id: Scenario used to resolve the default output path.
    :param file_path: Optional override for the events file path.
    :return: Iterator of event attribute mappings in file order.
    """
    if file_path is None:
        file_path = Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, scenario_id, f"{scenario_id}_events.xml")

    try:
        pending_events = []
        parser = expat.ParserCreate()

        def collect_event(element_name, attributes):
            if element_name == "event":
                pending_events.append(attributes)

        parser.StartElementHandler = collect_event
        open_file = igzip.open if file_path.suffix == ".gz" else open
        with open_file(file_path, "rb") as xml_file:
            while chunk := xml_file.read(4 * 1024 * 1024):
                parser.Parse(chunk, False)
                yield from pending_events
                pending_events.clear()

            parser.Parse(b"", True)
            yield from pending_events

    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return
    except expat.ExpatError as e:
        print(f"XML parsing error in {file_path}: {e}")
        return


def get_scenario_stats(scenario_id: str, name: str) -> pd.DataFrame:
    """
    Load a scenario's statistics from Parquet. File updates invalidate the cached result.

    :param scenario_id: Scenario identifier.
    :param name: Statistics filename, such as hub_stats.parquet.
    :return: DataFrame with the statistics, or an empty DataFrame if the file is missing.
    """
    file_path = Path(FLEET_SIMULATION_OUTPUT_DATA_DIR, f"{scenario_id}", name)

    if file_path.exists():
        try:
            return _read_cached(file_path)
        except FileNotFoundError:
            pass

    return pd.DataFrame()


def get_hub_network_attributes(network_id: str) -> dict:
    """
    Load hub attributes from the network GraphML file.

    :param network_id: Network identifier, such as n-001.
    :return: Dictionary keyed by hub ID, with grid connection power in kW and counts of chargers and truck parking spaces.
    """
    try:
        gdf_nodes, _ = get_network_gdf(network_id)

        hub_attrs = {}
        for _, node in gdf_nodes.iterrows():
            if node.get('hub_id'):
                hub_attrs[node['hub_id']] = {
                    'grid_connection_power': float(node.get('grid_connection_power', 0)) if pd.notna(node.get('grid_connection_power')) else None,
                    'num_charging_points': int(float(node.get('num_charging_points', 0))) if pd.notna(node.get('num_charging_points')) else None,
                    'num_truck_parking_spaces': int(float(node.get('num_truck_parking_spaces', 0))) if pd.notna(node.get('num_truck_parking_spaces')) else None
                }

        return hub_attrs
    except Exception as e:
        print(f"Warning: Could not load hub network attributes for {network_id}: {e}", file=sys.stderr)
        return {}


def get_osmnx_graph(path, keep="all"):
    """
    Load a stored GraphML graph and restore integer node IDs.

    :param path: Path to the GraphML file.
    :param keep: Use all, weakly_connected, or strongly_connected to choose the retained component.
    :return: Loaded OSMnx graph.
    :raises NotImplementedError: If keep is unsupported.
    """
    path = Path(path)
    G = ox.load_graphml(path,
                        node_dtypes={"x": float, "y": float, "street_count": int,
                                     "elevation": float, "hub_id": str,
                                     "grid_connection_power": float, "num_charging_points": lambda value: int(float(value)),
                                     "num_truck_parking_spaces": lambda value: int(float(value))},
                        edge_dtypes={"ref": str, "highway": str, "maxspeed": str,
                                     "length": float, "speed_kph": float, "travel_time": float,
                                     # Restore simulation-specific energy attributes as numbers.
                                     "energy_consumption_loaded": float, "energy_consumption_unloaded": float})
    G = nx.relabel_nodes(G, lambda x: int(x))
    if keep=="weakly_connected":
        G = ox.truncate.largest_component(G, strongly=False)
    elif keep=="strongly_connected":
        G = ox.truncate.largest_component(G, strongly=True)
    elif keep == "all":
        pass
    else:
        raise NotImplementedError(f"Param {keep} is not implemented")

    return G


def get_regional_legs(scn_data: ScenarioData, crs) -> gpd.GeoDataFrame:
    """
    Load regional legs for the scenario network and assign a CRS to their coordinates.

    :param scn_data: Scenario that identifies the network.
    :param crs: Coordinate reference system of the stored coordinates.
    :return: GeoDataFrame with region_coords as the active geometry.
    :raises AssertionError: If the network has no regional legs.
    """
    regional_legs = query_df_from_db("query_regional_legs", cache_result=False, geom_cols=["region_coords"],
                                     params={"network_id": scn_data.network_id})

    assert len(regional_legs) > 0, f"No regional legs found for network {scn_data.network_id}"

    regional_legs = gpd.GeoDataFrame(regional_legs, geometry="region_coords", crs=crs)

    return regional_legs


def get_file_mtime(file_path):
    """
    Read a file's modification time for cache invalidation.

    :param file_path: Path to the file.
    :return: Modification timestamp in seconds, or zero if the file is missing.
    """
    try:
        return Path(file_path).stat().st_mtime
    except (FileNotFoundError, OSError):
        return 0


def get_network_gdf(network_id):
    """Read the hub network GraphML into tabular form."""
    G = nx.read_graphml(os.path.join(HUB_NETWORK_DIR, network_id, "hub_network.graphml"))

    pos = {}
    nodes_data = []

    for node, data in G.nodes(data=True):
        if 'x' in data and 'y' in data:
            x, y = float(data['x']), float(data['y'])
            pos[node] = (x, y)

            node_info = {
                'node_id': node,
                'geometry': Point(x, y)
            }
            node_info.update({k: v for k, v in data.items() if k not in ['x', 'y']})
            nodes_data.append(node_info)

    if not pos:
        raise ValueError("No coordinates found in the GraphML file.")

    gdf_nodes = gpd.GeoDataFrame(nodes_data, crs="EPSG:4326")

    edges_data = []
    for source, target, data in G.edges(data=True):
        if source in pos and target in pos:
            edge_info = {
                'source': source,
                'target': target,
                'geometry': LineString([Point(pos[source]), Point(pos[target])])
            }

            edge_info.update({k: v for k, v in data.items() if k != 'geometry'})
            edges_data.append(edge_info)
    gdf_edges = gpd.GeoDataFrame(edges_data, crs="EPSG:4326")

    return gdf_nodes, gdf_edges
