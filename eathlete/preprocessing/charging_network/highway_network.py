from eathlete.filepaths_config import PROCESSED_DATA_DIR, CACHE
from eathlete.utils.access import get_osmnx_graph
from eathlete.utils.store import save_graph_to_file
from eathlete.utils.network import filter_graph_by_way_types, HighwayNodeCollector, HighwayWriter
from eathlete.utils.parameterization import get_truck_speed
from eathlete.preprocessing.parser.parser_01_nuts_geodata import read_in_01_nuts_geodata
from eathlete.preprocessing.config import HIGHWAY_TYPES, GEOFABRIK_URL_MAPPING

import os
import ast
import osmium
import networkx as nx
import osmnx as ox
import osmnx.settings
import pandas as pd
from urllib.request import urlretrieve
from shapely import Point, LineString
from joblib import Memory
from pathlib import Path

# osmnx settings
ox.settings.cache_folder = Path(CACHE, "osmnx")
ox.settings.useful_tags_node = list(dict.fromkeys(ox.settings.useful_tags_node + ["highway", "name", "ref"]))
# ox.settings.overpass_rate_limit = False
# ox.settings.max_query_area_size = 2_500_000_000_000  # default * 20
# ox.settings.requests_timeout = 600
# ox.settings.overpass_url = "https://overpass.private.coffee/api"
ox.settings.elevation_url_template = "https://api.opentopodata.org/v1/aster30m?locations={locations}"

# cache
cache = Memory(location=Path(CACHE, "network_preprocessing"), verbose=1)


def check_elevation_api():
    test_graph = nx.MultiDiGraph(crs="EPSG:4326")
    test_graph.add_node(0, x=13.4050, y=52.5200)

    try:
        ox.add_node_elevations_google(test_graph, batch_size=1)
        elevation = float(test_graph.nodes[0].get("elevation"))
        if pd.isna(elevation):
            raise ValueError("OpenTopoData returned no elevation")
        print(f"OpenTopoData elevation preflight succeeded ({elevation} m)")
    except Exception as exc:
        raise RuntimeError("OpenTopoData elevation preflight failed") from exc


def import_complete_highway_network(location_code, region_name, storage_dir):
    storage_path = Path(storage_dir, "complete_highway_network.graphml")
    # download complete street network data from OSM and construct a MultiDiGraph model
    try:
        G_complete_highway = get_osmnx_graph(storage_path)
        print(f"Found a processed complete highway network for {region_name}")
    except FileNotFoundError:
        # more information on filtering: https://wiki.openstreetmap.org/wiki/Key:highway
        print(f"Preprocessing the complete highway network for {region_name}...")

        extract_dir = Path(CACHE, "osm", location_code)
        extract_dir.mkdir(parents=True, exist_ok=True)
        pbf_path = extract_dir / "latest.osm.pbf"
        filtered_path = extract_dir / "highways.osm.bz2"

        urlretrieve(GEOFABRIK_URL_MAPPING[location_code], pbf_path)

        collector = HighwayNodeCollector(highway_types=HIGHWAY_TYPES)
        collector.apply_file(str(pbf_path), locations=False)

        filtered_path.unlink(missing_ok=True)
        writer = osmium.SimpleWriter(str(filtered_path))
        HighwayWriter(HIGHWAY_TYPES, writer, collector.node_ids).apply_file(str(pbf_path), locations=False)
        writer.close()

        G_complete_highway = ox.graph_from_xml(filtered_path,
                                               simplify=True,
                                               retain_all=False,  # return only the largest connected component
                                               bidirectional=False)  # do not simplify oneway links

        # set edge (driving) speeds
        G_complete_highway = set_edge_speed(G_complete_highway)
        # calculate travel times based on specified max speed for trucks
        G_complete_highway = ox.add_edge_travel_times(G_complete_highway)

        save_graph_to_file(G_complete_highway, storage_dir, "complete_highway_network", generate_html=False)

    return G_complete_highway


@cache.cache
def get_motorway_junctions(storage_dir) -> list[dict]:
    """Find junctions used to connect directed motorway segments."""
    all_highway_path = Path(storage_dir, "complete_highway_network.graphml")
    G_all_highways = get_osmnx_graph(all_highway_path)
    motorway_path = Path(storage_dir, "motorway_network.graphml")
    G_motorway = get_osmnx_graph(motorway_path, keep="weakly_connected")
    G_motorway_without_links = filter_graph_by_way_types(G_motorway, way_types=["motorway"])
    all_highway_nodes = set(G_all_highways.nodes)

    junction_node_ids = []
    for node_id, data in G_all_highways.nodes(data=True):
        name = data.get("name")
        ref = data.get("ref")
        if (data.get("highway") == "motorway_junction"
                and name is not None
                and ref is not None
                and not str(name).startswith(("Kreuz ", "Dreieck ", "Autobahndreieck "))):
            junction_node_ids.append(node_id)

    # save the obtained data for later inspection
    junction_data = []
    for node_id in junction_node_ids:
        # Identify the destination node of the nearest not directly connected edge to a given point.
        none_dict = {"node_id": node_id, "opposite_edge_distance_km": None,
                     "opposite_node_id": None, "opposite_node_position": None}

        # remove edges connected to the junction from the graph
        G_temp = G_motorway_without_links.copy()
        # there might be road constructions where the junction point is connecting only motorway links,
        # in this case it is sufficient that all surrounding links are removed (which is the case for G_temp)
        if node_id in G_temp.nodes():
            G_temp.remove_edges_from(list(G_temp.out_edges(node_id)) + list(G_temp.in_edges(node_id)))
        else:
            junction_data.append(none_dict)
            continue

        # take the destination node (v) of the nearest edge as corresponding point on the highway network
        got_valid_opposite_node = False
        node_data = G_all_highways.nodes[node_id]
        ((u, opposite_node_id, k), dist) = ox.distance.nearest_edges(G_temp, node_data["x"], node_data["y"],
                                                                     return_dist=True)

        counter = 0
        while not got_valid_opposite_node:

            if opposite_node_id in all_highway_nodes:
                got_valid_opposite_node = True
            else:
                edge = G_temp.out_edges(opposite_node_id)
                if len(edge) > 0:
                    opposite_node_id = list(edge)[0][1]
                    if len(edge) > 1:
                        print("ATTENTION: multiple out edges detected when determining the nearest opposite node. "
                              "Continuing with the first edge in the list.")
                if len(edge) == 0:
                    # if a node has not outgoing edges, try u (root node of opposite edge)
                    opposite_node_id = u
                    if opposite_node_id in all_highway_nodes:
                        got_valid_opposite_node = True
                    else:  # if this also does not work, the junction is discarded
                        junction_data.append(none_dict)
                        continue

                # if the detected opposite node is not in the graph, take the end node of the outgoing edge
                # until a valid node is found
                counter += 1
                print(f"Trying to find a valid opposite node ID for node {node_id}. "
                      f"Currently testing subsequent node number {counter}.")

        opposite_node_data = G_motorway.nodes[opposite_node_id]
        opposite_node_position = Point(opposite_node_data["x"], opposite_node_data["y"])

        junction_data.append({"node_id": node_id,   # convert from degrees to km (approx. 1 degree ≈ 111 km)
                              "opposite_edge_distance_km": dist * 111,
                              "opposite_node_id": opposite_node_id,
                              "opposite_node_position": opposite_node_position})

    junctions = pd.DataFrame(junction_data)
    junctions = junctions.dropna(subset=["opposite_node_id"])  # drop all junctions without valid opposite node
    # drop all junctions without valid start node because missing start nodes are an indicator of useless junctions
    missing_start_nodes = set(junctions["node_id"]) - all_highway_nodes
    junctions = junctions[~junctions["node_id"].isin(missing_start_nodes)]
    print("Removed the following invalid junctions:", missing_start_nodes)

    junction_dict_list = junctions.to_dict("records")

    return junction_dict_list


@cache.cache
def get_junction_turn_routes(storage_dir):
    graph_path = Path(storage_dir, "complete_highway_network.graphml")
    all_highways_graph = get_osmnx_graph(graph_path, keep="weakly_connected")
    junction_dict = get_motorway_junctions(storage_dir)

    junction_turn_routes = []
    for junction in junction_dict:
        # get the node IDs of the route to the opposite point
        # non-connected parts of the highway are excluded when determining the junctions (done based on graph nodes)
        start_node = junction["node_id"]
        end_node = junction["opposite_node_id"]
        route_nodes = ox.routing.shortest_path(all_highways_graph, orig=start_node, dest=end_node, weight="length")
        if route_nodes is None:
            # skip infeasible turn routes (e.g. from 3152542448 to 3152539258)
            print(f"Skipped infeasible junction turn route from {start_node} to {end_node}")
            continue
        route_nodes = [int(float(node_id)) for node_id in route_nodes]  # not all node IDs are returned as integers
        junction_turn_routes.append({"start_node": start_node,
                                     "end_node": end_node,
                                     "route_nodes": route_nodes})
    return junction_turn_routes


def set_edge_speed(G):
    for u, v, k, data in G.edges(data=True, keys=True):
        G[u][v][k]['speed_kph'] = get_speed_for_bet(data)  # Add travel time as weight
    return G


def get_speed_for_bet(data):
    """
    Choose the modelled speed of a battery-electric truck on a road edge.

    :param data: Edge attributes containing the highway type and optionally the speed limit.
    :return: Speed in km/h. Motorway speeds are capped by the modelled motorway speed. Other roads use the off-motorway average.
    """
    # use regular maxspeed on highways if it is lower than V_MAX_TRUCK_MOTORWAY
    truck_speeds = get_truck_speed()
    if data["highway"] == "motorway":
        speed = data.get("maxspeed")
        if isinstance(speed, list):  # Sometimes maxspeed is a list
            speed = speed[0]
        if isinstance(speed, (int, float, complex)):
            speed = min(speed, truck_speeds["v_avg_motorway"])
        elif type(speed) is str:
            try:  # If maxspeed is available, use it, otherwise set the default value
                speed = min(float(speed.split()[0]), truck_speeds["v_avg_motorway"])
            except ValueError:
                speed = truck_speeds["v_avg_motorway"]  # Default fallback speed if maxspeed is not numeric
        else:
            speed = truck_speeds["v_avg_motorway"]
    # use the average speed outside highways
    else:
        speed = truck_speeds["v_avg_off_highway"]

    return float(speed)


class HighwayNetworkGenerator:
    def __init__(self, nuts_str):
        """
        class to download and preprocess the highway network of the specified country, indicated by the respective NUTS
        ID. The resulting graph contains all streets on which the eATHLETEs can potentially drive, including
        highway junction turns. Specifically, this class
        1) downloads the complete highway network from a country using osmnx/Overpass, considered are all streets
        labeled in OSM as "highway". More details on the filter in the respective function.
        2) With the function preprocess, the downloaded graph is modified
            - edge speeds and travel times are added
            - junction turn routes are added. Since edges are unidirectional, this enables routing later.
            - node elevation information is added
            - edge bearing information is added

        :param nuts_str: NUTS ID of the country to download. Note that for bigger countries the regions must be
        processed individually
        """
        nuts_data = read_in_01_nuts_geodata(reference_year=2025)  # dummy ref year, only country data required
        self.region_name = nuts_data.loc[nuts_data["nuts_code"] == nuts_str, "region_name"].iloc[0]
        self.storage_dir = str(os.path.join(PROCESSED_DATA_DIR, "highway_network", nuts_str))
        os.makedirs(self.storage_dir, exist_ok=True)

        # graph containing all streets, used for adding turns
        self.G_all_highways = import_complete_highway_network(nuts_str, self.region_name, self.storage_dir)
        self.all_highway_nodes = set(self.G_all_highways.nodes)

        # graph to be modified by this class
        self.G_mod = self._generate_motorway_network()
        # return graph
        self.G_motorway = self.G_mod.copy()
        # only "motorway" edges, used for nearest edge determination
        self.G_motorway_without_links = filter_graph_by_way_types(self.G_mod.copy(), way_types=["motorway"])

    def preprocess(self):
        """Assemble the motorway network and add junction and elevation data."""
        if len(self.G_mod.edges) == 0:
            print(f"No motorway detected for region {self.region_name}, skipping preprocessing.")
            # baltic states have no highway
            save_graph_to_file(self.G_mod, self.storage_dir, "highway_network", generate_html=False)

        else:
            # add_junction_turns
            self.G_mod = self._add_junction_turns(self.G_mod)

            # add_elevation information
            print("Using the following API URL for elevation information: " + ox.settings.elevation_url_template)
            self.G_mod = ox.add_node_elevations_google(self.G_mod,  # add elevation information to the nodes
                                                       batch_size=100, pause=1)  # restrictions regarding API calls apply

            # add bearing information on edges
            self.G_mod = ox.add_edge_bearings(self.G_mod)

            # set edge (driving) speeds
            self.G_mod = set_edge_speed(self.G_mod)
            # calculate travel times based on specified max speed for trucks
            self.G_mod = ox.add_edge_travel_times(self.G_mod)

            # save the resulting highway network graph
            save_graph_to_file(self.G_mod, self.storage_dir, filename="highway_network", generate_html=True)

            return self.G_mod, self.G_motorway

    def _generate_motorway_network(self):
        try:
            motorway_network = get_osmnx_graph(Path(self.storage_dir, "motorway_network.graphml"))
        except FileNotFoundError:
            motorway_network = filter_graph_by_way_types(self.G_all_highways.copy(),
                                                         way_types=["motorway", "motorway_link"])
            save_graph_to_file(motorway_network, self.storage_dir, filename="motorway_network")

        return motorway_network

    def _add_junction_turns(self, G):
        # Identify all highway exits in the given highway network and add streets to enable turning at highway exits
        # Junctions are identified from the OSM node attributes retained in the complete highway graph.
        print("Adding junction turn routes to the motorway graph")

        junction_turn_routes = get_junction_turn_routes(self.storage_dir)

        turn_route_edges = {}

        for route in junction_turn_routes:
            # get the route edges from the all highways graph
            route_edges = self._get_route_edges(route["route_nodes"])
            turn_route_edges.update(route_edges)

        G = self._add_ways_to_graph(G, turn_route_edges)

        return G

    @staticmethod
    def _convert_osmid(str_value):
        """
        Restore OSM IDs serialized by GraphML. Simplified edges can contain multiple IDs.

        :param str_value: Serialized OSM ID or list of IDs.
        :return: Parsed ID or list, or the original string if parsing fails.
        """
        try:
            # Use ast.literal_eval to safely evaluate the string
            result = ast.literal_eval(str_value)
            return result
        except (ValueError, SyntaxError):
            # If it's not evaluable, it might be a simple integer string
            try:
                return int(str_value)  # Try converting to integer
            except ValueError:
                # If conversion fails, return the original string
                return str_value

    def _add_ways_to_graph(self, G, way_dict):
        """
        Add junction routes to the graph in place.

        :param G: Highway graph to update.
        :param way_dict: Mapping of ways to endpoint coordinates and edge attributes.
        :return: Updated graph.
        """
        # add nodes
        start_nodes = {way["start_node"]["osmid"]: (way["start_node"]["x"], way["start_node"]["y"]) for way in
                       way_dict.values()}
        end_nodes = {way["end_node"]["osmid"]: (way["end_node"]["x"], way["end_node"]["y"]) for way in
                     way_dict.values()}
        nodes = {**start_nodes, **end_nodes}
        additional_nodes = set(nodes.keys()) - set(G.nodes)
        for node in additional_nodes:
            G.add_node(node, x=nodes[node][0], y=nodes[node][1])

        # add ways (edges)
        for way in way_dict:
            start_node = way_dict[way]["start_node"]["osmid"]
            end_node = way_dict[way]["end_node"]["osmid"]

            edges_to_add = [(start_node, end_node)]

            # add edges in both directions if a way is not oneway
            if not way_dict[way].get("oneway", False):
                edges_to_add.append((end_node, start_node))

            for (u, v) in edges_to_add:
                if G.get_edge_data(u, v) is None:
                    if way_dict[way]["geometry"] is not None:  # avoid errors when reading in the resulting graph
                        geometry = way_dict[way]["geometry"]
                    else:
                        geometry = LineString([(way_dict[way]["start_node"]["x"], way_dict[way]["start_node"]["y"]),
                                               (way_dict[way]["end_node"]["x"], way_dict[way]["end_node"]["y"])])

                    G.add_edge(
                        u,
                        v,
                        osmid=self._convert_osmid(str(way_dict[way]["osmid"])),
                        geometry=geometry,
                        highway=way_dict[way]["highway"],
                        lanes=way_dict[way]["lanes"],
                        maxspeed=way_dict[way]["maxspeed"],
                        length=way_dict[way]["length"]
                    )

        return G

    def _get_route_edges(self, route_nodes):
        """
        translate route of node ids to route of edge (way) ids using the overpy (overpass) API
        :param route_nodes: list
        :return: route_edges: dict
        """
        route_edges = {}
        for node_id in route_nodes[:-1]:
            start_node_id = node_id
            end_node_id = route_nodes[route_nodes.index(start_node_id) + 1]
            route_edge = self.G_all_highways.get_edge_data(start_node_id, end_node_id)
            if len(route_edge) > 1:  # check if maybe multiple edges exist between two nodes, if yes pick the shortest
                edge_key, route_edge = min(route_edge.items(), key=lambda item: item[1]["length"])
                print(f"Multiple edges detected between nodes {start_node_id} and {end_node_id}. "
                      f"Picked shortest edge {route_edge["osmid"]} of type {route_edge["highway"]}")
            else:
                edge_key, route_edge = next(iter(route_edge.items()))

            start_node_data = self.G_all_highways.nodes[start_node_id]
            end_node_data = self.G_all_highways.nodes[end_node_id]
            route_edges[(start_node_id, end_node_id, edge_key)] = {"osmid": route_edge["osmid"],
                                                     "start_node": {"osmid": start_node_id,
                                                                    "x": start_node_data["x"],
                                                                    "y": start_node_data["y"]},
                                                     "end_node": {"osmid": end_node_id,
                                                                  "x": end_node_data["x"],
                                                                  "y": end_node_data["y"]},
                                                     "geometry": route_edge.get("geometry", None),
                                                     "highway": route_edge.get("highway", None),
                                                     "oneway": route_edge.get("oneway", None),
                                                     "lanes": route_edge.get("lanes", None),
                                                     "maxspeed": route_edge.get("maxspeed", None),
                                                     "length": route_edge["length"]
                                                     }

        return route_edges


if __name__ == "__main__":
    nuts_id = "DE"
    hn = HighwayNetworkGenerator(nuts_id)
    hn.preprocess()
