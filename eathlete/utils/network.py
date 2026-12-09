"""Filter road graphs, extract highways from OSM data, and validate network reference years."""

import osmium
import networkx as nx

from eathlete.utils.sql import query_df_from_db


def filter_graph_by_way_types(G, way_types: list):
    """
    Filter a road graph in place and remove isolated nodes.

    :param G: Graph to modify.
    :param way_types: Allowed values of the highway edge attribute.
    :return: The updated graph.
    """
    for u, v, data in G.copy().edges(data=True):
        if data.get("highway") not in way_types:
            G.remove_edge(u, v)

    isolated_nodes = [node for node, degree in G.degree() if degree == 0]
    G.remove_nodes_from(isolated_nodes)

    return G


class HighwayNodeCollector(osmium.SimpleHandler):
    """
    Collect node IDs referenced by eligible OSM highway ways.

    :param highway_types: Highway tag values to retain.
    """
    def __init__(self, highway_types: list):
        super().__init__()
        self.node_ids = set()
        self.highway_types = highway_types

    def way(self, way):
        if way.tags.get("highway") in self.highway_types:
            self.node_ids.update(node.ref for node in way.nodes)


class HighwayWriter(osmium.SimpleHandler):
    """
    Write selected nodes and highway ways to an OSM output.

    :param highway_types: Highway tag values to retain.
    :param writer: Osmium writer receiving the selected nodes and ways.
    :param node_ids: IDs of nodes to include.
    """
    def __init__(self, highway_types: list, writer, node_ids):
        super().__init__()
        self.writer = writer
        self.node_ids = node_ids
        self.highway_types = highway_types

    def node(self, node):
        if node.id in self.node_ids:
            self.writer.add_node(node)

    def way(self, way):
        if way.tags.get("highway") in self.highway_types:
            self.writer.add_way(way)


def validate_network_reference_year(network_id: str, reference_year: int):
    """
    Check that a scenario's data year matches the configured network year.

    :param network_id: Network configuration identifier.
    :param reference_year: Data reference year used by the scenario.
    :raises ValueError: If the network is unknown or its year differs.
    """
    network_reference_year = get_network_reference_year(network_id)
    if network_reference_year != int(reference_year):
        raise ValueError(
            f"Network config '{network_id}' uses reference year {network_reference_year}, "
            f"but generated scenarios use reference year {reference_year}."
        )


def get_network_reference_year(network_id: str) -> int:
    """
    Look up the network's reference year in PostgreSQL.

    :param network_id: Network configuration identifier.
    :return: Configured reference year as an integer.
    :raises ValueError: If the network is unknown.
    """
    network_df = query_df_from_db(filename="query_network_configs", cache_result=False)
    network_rows = network_df[network_df["network_id"].astype(str) == str(network_id)]
    if network_rows.empty:
        raise ValueError(f"Network config '{network_id}' is not specified in the database.")

    return int(network_rows.iloc[0]["reference_year"])
