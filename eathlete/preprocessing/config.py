# network preprocessing
"""Shared preprocessing settings for routes, networks, and demand."""

GEODETIC_SYSTEM = "EPSG:4326"
FACTOR_NETWORK_DISTANCE = 1.3  # distance in road network is approx. 1.3 times higher than beeline distance
# source: Wang et al. 2024
FACTOR_GRID_DISTANCE = 1.3  # assume the same value also for grid construction
# OSM node ID from a node in the middle of the specified region, used to sanity check reachability of the hubs
CONTROL_NODE = 1807866112

SEED = 42

# order preprocessing
GRAPH_HOPPER_BATCH_SIZE = 1000
GRAPH_HOPPER_URL = "http://192.168.101.60:8989"
GRAPH_HOPPER_PROFILE = "cp_truck_40t"
CONNECTION_RETRY_ATTEMPTS = 3
CONNECTION_RETRY_DELAY_S = 2
# Routable point on the A3/A5 network at Frankfurter Kreuz (longitude, latitude).
FRANKFURT_ROUTING_REFERENCE = (8.6045, 50.0523)

# geofabrik params for OSM download
GEOFABRIK_URL_MAPPING = {
    "DE": "https://download.geofabrik.de/europe/germany-latest.osm.pbf",
}
HIGHWAY_TYPES = (
    "motorway", "trunk", "primary", "secondary", "tertiary", "road",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
)

# conventional route preprocessing
SOC_BUFFER = 0.2  # L0/L5 arrival reserve and off-highway recharge threshold
LEN_DRIVING_STINT = 4.5 * 3600  # [s]

# hub network and swap hub calculation
HUB_SOC_BUFFER = 0.01

# comparison: charging network for conventional truck operation
# planned German fast charging network, 400 kW power per charging point --> network_id = 148
# battery capacity 500 kWh, BETOS strategy --> scenario_id 252
SCENARIO_ID_COMPARISON = 276

# scenario ids for queue testing
QUEUE_TEST_SCENARIOS = ['s-t03', 's-t04', 's-t06', 's-t07']


