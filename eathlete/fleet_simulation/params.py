# Scenario modes
"""Fleet simulation modes, scenario defaults, and shared model constants."""

TESTING_MODE = "testing"
CALIBRATION_MODE = "calibration"
EVALUATION_MODE = "evaluation"
SCENARIO_MODES = (TESTING_MODE, CALIBRATION_MODE, EVALUATION_MODE)

SCENARIO_MODE_DIRECTORIES = {
    TESTING_MODE: "testing",
    CALIBRATION_MODE: "calibration",
    EVALUATION_MODE: "scn_runs",
}

# Physics
FACTOR_KWH_TO_JOULE = 3600000

# OFF-DB MATSim preprocessing params, constant across all scenarios
MATSIM_CRS = "EPSG:3395"  # WGS 84 / World Mercator

# OFF-DB SIM PARAMS (no variation)
INITIAL_SOC = 1.0
INITIAL_HUB_SIZE = 10000
INITIAL_FLEET_SIZE = 150000

# Swapping and charging time parameters (see docs for detailed explanation)
PICKUP_DROPOFF_DURATION = 120  # [sec] must be >= timestep_size
CHARGER_PLUGGING_DURATION = 180  # [sec]
AUX_LINK_TRAVEL_TIME = 60  # [sec]
MANUAL_VEHICLE_COUPLING_DURATION = 240  # [sec]

REGIONAL_TRUCK_WAITING_TIME = 45 * 60  # [sec], one driving break
REGIONAL_ORDER_WAITING_TIME = 1 * 60 * 60  # [sec], trailers/orders waiting for a regional truck

# Postprocessing evaluation params
LONG_HAUL_ROUTE_LENGTH_THRESHOLD_KM = 300

# mileage based on Regulation (EU) 2019/1242, Annex I, Table 4
LONG_HAUL_MILEAGE = 116000
REGIONAL_MILEAGE = 78000
AVERAGE_MILEAGE = 90000  # based on NUM_MANUAL_TRUCKS and simulated distance

# truck number based on KBA data (\cite{KBA2026Fahrzeugbestand}: 382 000 vehicles above 20t)
NUM_MANUAL_TRUCKS = 380000  # rounded fleet baseline for L0 utilization

# Fixed battery capacity [kWh] and charging power [kW] per automation level for the transition analysis
TRANSITION_SETTINGS = {
    "L0": {"truck_battery_capacity": 600, "charging_power_kw": 400},
    "L4": {"truck_battery_capacity": 200, "charging_power_kw": 400},
    "L5": {"truck_battery_capacity": 600, "charging_power_kw": 400},
}

# Testing params
DEFAULT_TEST_SCENARIO_IDS = ["s-t01", "s-t04", "s-t07"]

# Charger defaults by scenario type (L4, L0, L5 respectively).
DEFAULT_CHARGER_REDUCTION_FACTORS = {
    "hub": 0.6,
    "manual": 0.6,
    "autonomous": 0.6,
}

# Scenario generation defaults
DEFAULT_SCENARIO_SETTINGS = {
    "include_transit_traffic": True,
    "truck_battery_capacity": 500,
    "share_hub_based": 1.0,
    "num_autonomous_trucks": INITIAL_FLEET_SIZE,
    "timestep_size": 60,
    "scenario_type": "hub",
    "charging_power_kw": 400,
    "min_soc": 0.8,  # verified by calibration
    "opt_chargers": DEFAULT_CHARGER_REDUCTION_FACTORS["hub"],  # verified by calibration
    "opt_vehicles": 0.9,  # verified by calibration
}
EFFECTIVE_CHARGING_POWER_PER_GRID_CONNECTION_POINT_KW = 400
