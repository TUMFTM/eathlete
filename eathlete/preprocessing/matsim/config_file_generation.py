from eathlete.preprocessing.config import FACTOR_NETWORK_DISTANCE, SOC_BUFFER
from eathlete.utils.parameterization import get_truck_speed
from eathlete.fleet_simulation.params import PICKUP_DROPOFF_DURATION, MATSIM_CRS
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path


# Helper to add module with params
def add_module(name, root, params=None, param_sets=None):
    def add_param_set(parent, param_set):
        ps = ET.SubElement(parent, 'parameterset', type=param_set['type'])

        # FIRST: add nested parametersets
        for nested in param_set.get('param_sets', []):
            add_param_set(ps, nested)

        # THEN: add params
        for key, value in param_set.get('params', {}).items():
            ET.SubElement(ps, 'param', name=key, value=value)

    module = ET.SubElement(root, 'module', name=name)

    if params:
        for key, value in params.items():
            ET.SubElement(module, 'param', name=key, value=value)
    if param_sets:
        for param_set in param_sets:
            add_param_set(module, param_set)


def generate_matsim_config_file(scenario_data):
    """
    Write config.xml with references to the scenario's MATSim input files.

    :param scenario_data: Scenario parameters and input and output paths.
    """
    scenario_dir = scenario_data.paths["input"]
    output_dir = scenario_data.paths["output"]

    root = ET.Element("config")

    # MATSim core config
    # Network
    add_module("network", root, {
        "inputNetworkFile": f"{scenario_dir}/hub_graph.xml",
    })

    # Plans
    add_module("plans", root, {
        "inputPlansFile": f"{scenario_dir}/input_plan.xml",
    })

    # Vehicles
    add_module(name="vehicles", root=root, params={
        "vehiclesFile": f"{scenario_dir}/evehicles.xml"
    })

    # DVRP: initial travel times
    add_module(name="dvrp", root=root, params={
        "initialTravelTimesFile": f"{scenario_dir}/link_travel_times.csv.gz",
        "networkModes": "taxi"
    })

    # Global
    add_module("global", root, {
        "randomSeed": str(42),
        "coordinateSystem": MATSIM_CRS,
        "numberOfThreads": "1"  # Use a single thread for debugging.
    })

    # Controller
    add_module("controller", root, {
        "outputDirectory": f"{output_dir}",
        "overwriteFiles": "deleteDirectoryIfExists",
        "writeEventsInterval": "1",
        "writePlansInterval": "1",
        "eventsFileFormat": "xml",
        "firstIteration": "0",
        "lastIteration": "0",

    })

    # QSim
    add_module("qsim", root, {
        "simStarttimeInterpretation": "onlyUseStarttime",
        "insertingWaitingVehiclesBeforeDrivingVehicles": "true",
        "snapshotStyle": "queue",
        "flowCapacityFactor": "100.0",
        "startTime": "0",
        "endTime": str(scenario_data.fleet_simulation_params["sim_timesteps"]),
        "timeStepSize": str(scenario_data.fleet_simulation_params["timestep_size"]),
    })

    add_module("travelTimeCalculator", root, {
        "travelTimeBinSize": str(scenario_data.fleet_simulation_params["sim_timesteps"]),
        "maxTime": str(scenario_data.fleet_simulation_params["sim_timesteps"]),
    })

    add_module(name="routing", root=root, params={
        "accessEgressType": "accessEgressModeToLink"
    }, param_sets=
        [{"type": "teleportedModeParameters", "params": {
            "mode": "walk",
            "teleportedModeSpeed": str(get_truck_speed()["v_avg_off_highway"] / 3.6),
            "beelineDistanceFactor": str(FACTOR_NETWORK_DISTANCE),
        }},
         ]
    )

    # Scoring, define activity types
    typical_duration = "0:00:01"  # dummy, scoring is not used
    add_module("scoring", root, params={
    }, param_sets=[
        {"type": "activityParams", "params":
            {"activityType": "order_issued",
             "typicalDuration": typical_duration}},  # typical duration is overwritten by end time
        {"type": "activityParams", "params":
            {"activityType": "order_completed",
             "typicalDuration": typical_duration}},  # typical duration is overwritten by end time
        {"type": "activityParams", "params":
            {"activityType": "trailer_drop_off_av",
             "typicalDuration": typical_duration
             }},
        {"type": "activityParams", "params":
            {"activityType": "trailer_pick_up_av",
             "typicalDuration": typical_duration
             }},
        {"type": "activityParams", "params":
            {"activityType": "trailer_drop_off_mv",
             "typicalDuration": typical_duration
             }},
        {"type": "activityParams", "params":
            {"activityType": "trailer_pick_up_mv",
             "typicalDuration": typical_duration
             }},
        {"type": "activityParams", "params":
            {"activityType": "wait_for_charge",
             "typicalDuration": typical_duration
             }},
        {"type": "activityParams", "params":
            {"activityType": "order_completion",
             "typicalDuration": typical_duration
             }},
        {"type": "activityParams", "params":
            {"activityType": "charger_plugging",
             "typicalDuration": typical_duration
             }},

        {"type": "modeParams", "params":
            {"mode": "taxi",
             "marginalUtilityOfTraveling_util_hr": "-6.0",
             "marginalUtilityOfDistance_util_m": "0.0",
             "monetaryDistanceRate": "0.0"}},
        {"type": "modeParams", "params":
            {"mode": "walk",
             "marginalUtilityOfTraveling_util_hr": "-6.0",
             "marginalUtilityOfDistance_util_m": "0.0",
             "monetaryDistanceRate": "0.0"}},
        {"type": "modeParams", "params":
            {"mode": "car",
             "marginalUtilityOfTraveling_util_hr": "-6.0",
             "marginalUtilityOfDistance_util_m": "0.0",
             "monetaryDistanceRate": "0.0"}}
    ]
    )

    # Replanning
    add_module("replanning", root, {
        # We focus only on DynAgents. "Standard" agents do not change their behaviour
        "maxAgentPlanMemorySize": "1",
        "ModuleProbability_1": "1.0",
        "Module_1": "KeepLastSelected"
    })

    # additional contribs
    # built based on: https://github.com/matsim-org/matsim-libs/blob/d177b8018f38da18fb110bac76594186c4314291/examples/scenarios/mielec/mielec_etaxi_config.xml

    # TAXI contrib
    add_module(name="multiModeTaxi", root=root, params={}, param_sets=[
            {"type": "taxi", "params": {
                "destinationKnown": "false", # If false, the drop-off location remains unknown to the optimizer and scheduler until the end of pickup
                "vehicleDiversion": "false",
                "pickupDuration": str(PICKUP_DROPOFF_DURATION),  # MATSim requires positive durations even when activities handle the handoff.
                "dropoffDuration": str(PICKUP_DROPOFF_DURATION),
                "onlineVehicleTracker": "false",
                "taxisFile": f"{scenario_dir}/dvrp_vehicles.xml",
                # An XML file specifying the taxi fleet. The file format according to dvrp_vehicles_v1.dtd
                # To create your own vehicles, see org.matsim.contrib.av.vehicles.CreateTaxiVehicles
                "timeProfiles": "true",
                # If true, time profiles of vehicle statuses (i.e. current task type) and the number of unplanned requests
                "detailedStats": "false",
                "breakIfNotAllRequestsServed": "false",
                # "changeStartLinkToLastLinkInSchedule": "true",
                # CUSTOM PARAM to override hardcoded internal settings
                "maxWaitTime": str(scenario_data.fleet_simulation_params["sim_timesteps"])  # set max waiting time to sim duration
            },
             "param_sets": [
                 {"type": "RuleBasedETaxiOptimizer",
                  "params": {
                      "minSoc": str(scenario_data.fleet_simulation_params["min_soc"]),  # for taxis before scheduling a charging activity
                      #  "socCheckTimeStep": "1", bound to qsim timestep size
                  },
                  "param_sets": [
                      {
                          "type": "RuleBasedTaxiOptimizer",
                          "params": {}
                      }]
                  }]
             }]
    )

    # EV contrib
    add_module(name="ev", root=root, params={
        "chargersFile": f"{scenario_dir}/charger_network.xml",
        "minArivalSoc": str(SOC_BUFFER),
        #  "chargeTimeStep": str(scenario_data.fleet_simulation_params["timestep_size"]), bound to qsim timestep size
        # DO NOT CHANGE this parameter: charging process won't be started
        # @ Comment("charging will be simulated every 'chargeTimeStep'-th time step")
        "minChargingTime": "1",  # @Comment("Minimum activity duration for charging. Used in EvNetwork Routing.")
        "enforceChargingInteractionDuration": "false",
        #  @Comment("If true, prolongs the charging interaction for the amount of time waiting in the charger queue
        #  (plus 1 second), i.e.enforces that charging interactions are undertaken as long as initially planned
        #  (by EVNetworkRoutingModule). Default is false.")
        "analysisOutputs": "TimeProfiles",
        "initialSocBehavior": "UpdateAfterIteration",
        # @ Comment("determines whether the resulting SoC at the end of the iteration X is set to be the initial SoC"
        # "in iteration X+1 for each EV.")
    })

    ET.indent(root, space="    ", level=0)  # print pretty

    with open(Path(scenario_dir, "config.xml"), "w", encoding="utf-8") as config_file:
        config_file.write(
            '<?xml version="1.0" ?>\n<!DOCTYPE config SYSTEM "http://www.matsim.org/files/dtd/config_v2.dtd">\n')
        config_file.write(
            f'<!--created on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} for scenario nr. '
            f'{scenario_data.scenario_id} and network nr. {scenario_data.network_id}-->\n')
        config_file.write(ET.tostring(root, encoding="unicode", method="xml"))
        config_file.close()

