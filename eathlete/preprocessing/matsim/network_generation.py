from eathlete.preprocessing.config import GEODETIC_SYSTEM
from eathlete.fleet_simulation.params import MATSIM_CRS, FACTOR_KWH_TO_JOULE, AUX_LINK_TRAVEL_TIME, INITIAL_HUB_SIZE
from eathlete.utils.access import get_osmnx_graph, get_regional_legs
from eathlete.utils.schemas import ScenarioData

import os
import geopandas as gpd
import xml.etree.ElementTree as ET
from datetime import datetime
from shapely.geometry import Point


'''
Preprocessing functions for all network-related input files for MATSim. Specifically, a hub network xml (MATSim core) 
and a charger xml (for EV contrib) are created, both with a separate function. MATSim requires a csv table with
travel times on the edges, due to its scenario dependency, this file is generated together with the input plans.
'''

def convert_nodes_crs(G, source_crs: str, target_crs: str):
    """
    Transform the coordinates of graph nodes.

    :param G: NetworkX graph whose nodes have x and y attributes.
    :param source_crs: Coordinate reference system of the graph.
    :param target_crs: Coordinate reference system for the output.
    :return: GeoDataFrame with node IDs, transformed geometries, and source attributes.
    """
    node_records = []
    for node_id, data in G.nodes(data=True):
        point = Point(data["x"], data["y"])
        record = {"node_id": node_id, "geometry": point, **data}
        node_records.append(record)

    gdf = gpd.GeoDataFrame(node_records, crs=source_crs)
    gdf = gdf.to_crs(target_crs)
    return gdf


# --- HUB NETWORK GENERATION ---
def generate_network_xml(scenario_data: ScenarioData, default_lanes=3):
    """
    Write the scenario network in MATSim XML format.

    :param scenario_data: Scenario with the network configuration and input paths.
    :param default_lanes: Default lane count used for generated links. Defaults to three.
    """
    # Create XML structure
    network = ET.Element("network", attrib={"name": f"{scenario_data.network_data.network_id}"})
    nodes_elem = ET.SubElement(network, "nodes")
    links_elem = ET.SubElement(network, "links")

    # switch CRS to MATSim-compatible format
    hub_graph = get_osmnx_graph(scenario_data.network_data.paths["hub_network"])
    node_data = convert_nodes_crs(hub_graph, source_crs=GEODETIC_SYSTEM, target_crs=MATSIM_CRS)
    regional_leg_gdf = get_regional_legs(scenario_data, crs=GEODETIC_SYSTEM).to_crs(MATSIM_CRS)

    # add network nodes
    for idx, node in node_data.iterrows():
        x_coord = str(node.geometry.x)
        y_coord = str(node.geometry.y)

        # add graph nodes to xml
        ET.SubElement(nodes_elem, "node", {"id": str(node["node_id"]), "x": x_coord, "y": y_coord})

        # since charging happens on edges in MATSim, auxiliary nodes (and thus edges) are added for each hub,
        # one auxiliary node represents trailer switching (MATSim persons entering/leaving vehicles) (named with hub ID)
        # and the other auxiliary node represents the charging (named hub ID _plugs)

        # auxiliary node for hub operation links (charging, coupling, decoupling, parking)
        ET.SubElement(nodes_elem, "node", {"id": node["hub_id"], "x": x_coord, "y": y_coord})

        # auxiliary node for manual order completion
        ET.SubElement(nodes_elem, "node", {"id": f"{node["hub_id"]}-order_completion", "x": x_coord, "y": y_coord})

    # add one node for each NUTS region - hub pair (start and end points of transport orders)
    # each regional leg has such a node
    # legs are directed, since hubs are also placed on one side of the highway (i.e., directed),
    # links are not necessarily bidirectional and outbound links also require the creation of suitable links
    node_ids = set()
    for idx, leg in regional_leg_gdf.iterrows():
        if leg["direction"] == "inbound":
            nuts_id = leg["origin_id"]
            hub_id = leg["destination_id"]
        else:
            nuts_id = leg["destination_id"]
            hub_id = leg["origin_id"]

        node_id = f"{nuts_id}-{hub_id}-node"

        if node_id not in node_ids:
            node_ids.add(node_id)
            ET.SubElement(nodes_elem, "node", {
                "id": node_id,
                "x": str(leg["region_coords"].x),
                "y": str(leg["region_coords"].y)
            })

    # add links
    for u, v, key, data in hub_graph.edges(keys=True, data=True):
        link_id = f"{u}-{v}"
        length = data["length"]
        speed_mps = length / data["travel_time"]
        capacity = str(100000000000)  # infinite capacity on links
        modes = "taxi, car"
        # energy consumptions are provided in kWh, MATSIM needs them in Joule
        energy_consumption_loaded = data["energy_consumption_loaded"] * FACTOR_KWH_TO_JOULE  # [J]
        energy_consumption_unloaded = data["energy_consumption_unloaded"] * FACTOR_KWH_TO_JOULE  # [J]

        link_dict = {"link_id": link_id, "start_node": u, "end_node": v, "length": f"{length:.2f}",
                     "freespeed": f"{speed_mps:.2f}", "capacity": f"{capacity}", "permlanes": str(default_lanes),
                     "modes": modes, "energy_consumption_loaded": f"{energy_consumption_loaded}",
                     "energy_consumption_unloaded": f"{energy_consumption_unloaded}"}
        add_link(links_elem, link_dict)

    # add links to auxiliary hubs
    for node_id, data in hub_graph.nodes(data=True):
        hub_id = data["hub_id"]
        modes = "taxi, car"
        aux_link_len = str(AUX_LINK_TRAVEL_TIME)
        aux_link_capacity = str(1000000)  # infinite capacity on aux links
        energy_consumption_loaded = "0"
        energy_consumption_unloaded = "0"  # set energy consumption to 0 on aux links to avoid unintended sim behavior

        # add a decoupling and charging link
        decoupling_link_id = f"{hub_id}-decoupling_charging_parking"
        decoupling_link_dict = {"link_id": decoupling_link_id, "start_node": node_id, "end_node": hub_id,
                                "length": aux_link_len, "freespeed": "1", "capacity": aux_link_capacity,
                                "permlanes": "1", "modes": modes,
                                "energy_consumption_loaded": f"{energy_consumption_loaded}",
                                "energy_consumption_unloaded": f"{energy_consumption_unloaded}"}
        add_link(links_elem, decoupling_link_dict)

        # add a coupling link
        coupling_link_id = f"{hub_id}-coupling"
        coupling_link_dict = {"link_id": coupling_link_id, "start_node": hub_id, "end_node": node_id,
                              "length": aux_link_len, "freespeed": "1", "capacity": aux_link_capacity,
                              "permlanes": "1", "modes": modes,
                              "energy_consumption_loaded": f"{energy_consumption_loaded}",
                              "energy_consumption_unloaded": f"{energy_consumption_unloaded}"}
        add_link(links_elem, coupling_link_dict)

        # add link for manual order completion
        order_completion_id = f'{hub_id}-order_completion_link'
        order_completion_dict = {"link_id": order_completion_id, "start_node": f"{hub_id}",
                                 "end_node": f'{hub_id}-order_completion', "length": aux_link_len, "freespeed": "1",
                                 "capacity": aux_link_capacity, "permlanes": "1", "modes": 'car',
                                 "energy_consumption_loaded": f"{scenario_data.truck_battery_capacity * 0.99 * FACTOR_KWH_TO_JOULE}",  # enforce charging before
                                 "energy_consumption_unloaded": f"{scenario_data.truck_battery_capacity * 0.99 * FACTOR_KWH_TO_JOULE}"}
        add_link(links_elem, order_completion_dict)

        # add link for manual order completion - dummy return since graph must be fully connected
        order_completion_id = f'{hub_id}-order_completion_link_dummy'
        order_completion_dict = {"link_id": order_completion_id, "start_node": f'{hub_id}-order_completion',
                                 "end_node": f"{hub_id}", "length": aux_link_len, "freespeed": "1",
                                 "capacity": aux_link_capacity, "permlanes": "1", "modes": 'car',
                                 "energy_consumption_loaded": f"{energy_consumption_loaded}",
                                 "energy_consumption_unloaded": f"{energy_consumption_unloaded}"}
        add_link(links_elem, order_completion_dict)

    # add regional leg links
    for idx, leg in regional_leg_gdf.iterrows():
        # determine NUTS ID and hub ID based on link direction
        if leg["direction"] == "inbound":
            nuts_id = leg["origin_id"]
            hub_id = leg["destination_id"]
            start_node = f"{nuts_id}-{hub_id}-node"
            end_node = hub_id
        else:
            nuts_id = leg["destination_id"]
            hub_id = leg["origin_id"]
            start_node = hub_id
            end_node = f"{nuts_id}-{hub_id}-node"

        regional_leg_capacity = str(1000000)  # infinite capacity on aux links
        regional_leg_length = leg["len_leg"]
        if regional_leg_length == 0:
            regional_leg_speed = 1.0  # zero length / positive speed preserves zero driving time
        else:
            if leg["travel_time"] != 0:
                regional_leg_speed = regional_leg_length / leg["travel_time"]
            else:
                regional_leg_speed = 8.3
        energy_consumption_loaded = "0"
        energy_consumption_unloaded = "0"  # set energy consumption to 0 for regional legs

        regional_link_data = {"link_id": f"{leg["origin_id"]}-{leg["destination_id"]}",
                             "start_node": start_node, "end_node": end_node,
                             "length": f"{regional_leg_length}",
                             "freespeed": f"{regional_leg_speed}",
                             "capacity": regional_leg_capacity, "permlanes": "1", "modes": "walk",
                             "energy_consumption_loaded": f"{energy_consumption_loaded}",
                             "energy_consumption_unloaded": f"{energy_consumption_unloaded}"}
        add_link(links_elem, regional_link_data)

    # Write to file
    tree = ET.ElementTree(network)
    ET.indent(tree, space="  ", level=0)  # print pretty
    filename = os.path.join(scenario_data.paths["input"], "hub_graph.xml")

    # Save the XML file
    with open(filename, "wt") as fh:
        # Write the XML declaration
        fh.write('<?xml version="1.0" encoding="utf-8"?>\n')

        # Write the doctype declaration
        fh.write('<!DOCTYPE network SYSTEM "http://www.matsim.org/files/dtd/network_v2.dtd">\n')

        # Write the root element
        fh.write(ET.tostring(network, encoding="unicode", method="xml"))

    print(f"MATSim network saved to: {filename}")


def add_link(links_elem, link_dict):
    link = ET.SubElement(links_elem, "link", {
        "id": str(link_dict["link_id"]),
        "from": str(link_dict["start_node"]),
        "to": str(link_dict["end_node"]),
        "length": str(link_dict["length"]),
        "freespeed": str(link_dict["freespeed"]),
        "capacity": str(link_dict["capacity"]),
        "permlanes": str(link_dict["permlanes"]),
        "oneway": "1",
        "modes": str(link_dict["modes"]),
    })

    # attributes container
    attributes = ET.SubElement(link, "attributes")

    # nested attribute for energy_consumption_loaded
    ET.SubElement(attributes, "attribute", {
        "name": "energy_consumption_loaded",
        "class": "java.lang.Double"
    }).text = str(link_dict["energy_consumption_loaded"])

    # nested attribute for energy_consumption_unloaded
    ET.SubElement(attributes, "attribute", {
        "name": "energy_consumption_unloaded",
        "class": "java.lang.Double"
    }).text = str(link_dict["energy_consumption_unloaded"])


# --- CHARGER XML GENERATION ---
def generate_charger_xml(scenario_data):
    """
    Write MATSim charger definitions for the scenario.

    :param scenario_data: Scenario settings and network used to determine charger locations and capacities.
    """
    network_data = scenario_data.network_data
    # open xml file for each charger network
    file_xml = open(os.path.join(scenario_data.paths["input"], "charger_network.xml"), "w")
    file_xml.write('<?xml version="1.0" encoding="utf-8"?>\n' +
                   '<!DOCTYPE chargers SYSTEM "http://matsim.org/files/dtd/chargers_v1.dtd">\n'
                   f'<!--charger network for scenario {scenario_data.scenario_id} and network {network_data.network_id}, ' +
                   f'created on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}-->\n')

    # create root element for charger network
    root = ET.Element("chargers")

    hub_graph = get_osmnx_graph(network_data.paths["hub_network"])
    # Optimization runs provide explicit capacities. Plain scenario runs use
    # the charger counts configured for the network.
    num_plugs = scenario_data.opt_params.get('num_chargers', network_data.num_plugs)

    for node_id, data in hub_graph.nodes(data=True):
        hub_id = data["hub_id"]
        plug_count = num_plugs.get(hub_id, INITIAL_HUB_SIZE)

        # Do not expose zero/negative-capacity chargers to MATSim.
        # Keep "0 chargers" semantics by skipping charger creation for this hub.
        if plug_count <= 0:
            continue

        ET.SubElement(root, "charger", attrib={"id": f"{hub_id}-plugs",
                                               "link": f"{hub_id}-decoupling_charging_parking",
                                               # if should be specified via graph: str(network_data.num_plugs[hub_id])
                                               "plug_count": str(plug_count),
                                               # in kW (!), checked with MATSIM docs
                                               "plug_power": str(scenario_data.charging_power),
                                               })

    ET.indent(root, space="  ", level=0)  # print pretty
    file_xml.write(ET.tostring(root, encoding="unicode", method="xml"))
    file_xml.close()


if __name__ == '__main__':
    from eathlete.utils.access import get_scenario_data
    scn_data = get_scenario_data("s-t01")

    generate_network_xml(scn_data)