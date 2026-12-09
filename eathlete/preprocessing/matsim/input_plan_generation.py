"""Write MATSim order plans and link travel-time inputs."""

from eathlete.preprocessing.config import GEODETIC_SYSTEM
from eathlete.utils.access import get_osmnx_graph, get_regional_legs
from eathlete.utils.formatting import timestamp_to_matsim_time, seconds_to_matsim_duration, round_to_timestep_seconds
from eathlete.fleet_simulation.params import (MATSIM_CRS, AUX_LINK_TRAVEL_TIME, CHARGER_PLUGGING_DURATION,
                                                     MANUAL_VEHICLE_COUPLING_DURATION, PICKUP_DROPOFF_DURATION)

import os
import xml.etree.ElementTree as ET
import pandas as pd
import geopandas as gpd
from datetime import datetime, timedelta
from pathlib import Path


def round_timestamp_up_to_timestep(timestamp: datetime, sim_start_date: datetime, timestep_size: int) -> datetime:
    """
    Align a timestamp to the simulation clock.

    :param timestamp: Timestamp to round up.
    :param sim_start_date: Simulation start timestamp used as the timestep origin.
    :param timestep_size: Length of one timestep in seconds.
    :return: Timestamp at the next boundary or the same timestamp if already aligned.
    """
    seconds_since_start = (timestamp - sim_start_date).total_seconds()
    rounded_seconds = round_to_timestep_seconds(seconds_since_start, timestep_size)
    return sim_start_date + timedelta(seconds=rounded_seconds)


def add_hub_order(plan, plan_data, sim_start_date, timestep_size):
    if plan_data["swap_points_loaded"] is None:
        plan_data["swap_points_loaded"] = []

    activity_duration = "00:00:00"  # activities are mostly dummies

    # Estimate the time needed at the trailer swap points.
    scheduling_time = timestep_size
    pickup_time_mv = MANUAL_VEHICLE_COUPLING_DURATION + timestep_size
    dropoff_time_mv = MANUAL_VEHICLE_COUPLING_DURATION
    pickup_time_av = PICKUP_DROPOFF_DURATION + AUX_LINK_TRAVEL_TIME + 4 * timestep_size  # see docs
    dropoff_time_av = PICKUP_DROPOFF_DURATION + AUX_LINK_TRAVEL_TIME + timestep_size

    min_swap_time = dropoff_time_mv + pickup_time_av + dropoff_time_av + pickup_time_mv + scheduling_time
    swap_time_av = dropoff_time_av + pickup_time_av + scheduling_time
    num_av_swaps = len(plan_data["swap_points_loaded"])
    total_travel_time = (round_to_timestep_seconds(plan_data["origin_leg_travel_time"], timestep_size) +
                         round_to_timestep_seconds(plan_data["route_travel_time"], timestep_size) +
                         round_to_timestep_seconds(plan_data["destination_leg_travel_time"], timestep_size) +
                         min_swap_time + num_av_swaps * swap_time_av)

    # get times for first route part
    start_time = plan_data["timestamp"].replace(second=0, microsecond=0) + timedelta(minutes=1)
    earliest_arrival_time = start_time + timedelta(seconds=total_travel_time)
    min_route_eta = plan_data["timestamp"] + timedelta(
        seconds=(
            plan_data["origin_leg_travel_time"]
            + plan_data["route_travel_time"]
            + plan_data["destination_leg_travel_time"]
        )
    )
    min_route_eta = round_timestamp_up_to_timestep(min_route_eta, sim_start_date, timestep_size)

    # convert times to a MATSim-readable format
    start_time_matsim = timestamp_to_matsim_time(start_time, sim_start_date)
    earliest_arrival_time_matsim = timestamp_to_matsim_time(earliest_arrival_time, sim_start_date)

    # regional leg from start point
    ET.SubElement(plan, "act", attrib={"type": "order_issued",
                                       "link": f"{plan_data["loading_region"]}-{plan_data["origin_hub_id"]}",
                                       "end_time": start_time_matsim,
                                       "x": str(plan_data["origin_coords"].x),
                                       "y": str(plan_data["origin_coords"].y)})

    ET.SubElement(plan, "leg", attrib={"mode": "walk"})  # walk/teleport from decoupling to coupling link

    ET.SubElement(plan, "act", attrib={"type": "trailer_drop_off_mv",  # the person "walks" directly to the trailer parking
                                       "link": f"{plan_data["origin_hub_id"]}-decoupling_charging_parking",
                                       "max_dur": seconds_to_matsim_duration(MANUAL_VEHICLE_COUPLING_DURATION)
                                       })

    # mandatory first autonomous leg
    ET.SubElement(plan, "leg", attrib={"mode": "walk"})

    ET.SubElement(plan, "act", attrib={"type": "trailer_pick_up_av",  # the person "walks" directly to the trailer parking
                                       "link": f"{plan_data["origin_hub_id"]}-coupling",
                                       "max_dur": activity_duration
                                       })

    ET.SubElement(plan, "leg", attrib={"mode": "taxi"})

    # add additional autonomous legs
    for swap_point in plan_data['swap_points_loaded']:  # skips the loop automatically if list is empty
        coupling_link_id = f"{swap_point["hub_id"]}-coupling"
        decoupling_link_id = f"{swap_point["hub_id"]}-decoupling_charging_parking"

        # add swapping activities to the input plan
        ET.SubElement(plan, "act",
                      attrib={"type": "trailer_drop_off_av",  # trailer is dropped off at intermediate hub
                              "link": decoupling_link_id,
                              "max_dur": activity_duration
                              })

        ET.SubElement(plan, "leg", attrib={"mode": "walk"})  # trailer "walks" to the coupling link

        ET.SubElement(plan, "act",
                      attrib={"type": "trailer_pick_up_av",  # the person "walks" directly to the trailer parking
                              "link": coupling_link_id,
                              "max_dur": activity_duration
                              })

        ET.SubElement(plan, "leg", attrib={"mode": "taxi"})

    # regional leg to the end destination
    ET.SubElement(plan, "act", attrib={"type": "trailer_drop_off_av",
                                       "link": f"{plan_data["destination_hub_id"]}-decoupling_charging_parking",
                                       "max_dur": activity_duration
                                       })

    ET.SubElement(plan, "leg", attrib={"mode": "walk"})

    ET.SubElement(plan, "act", attrib={"type": "trailer_pick_up_mv",  # the person "walks" directly to the trailer parking
                                       "link": f"{plan_data["destination_hub_id"]}-coupling",
                                       "max_dur": seconds_to_matsim_duration(MANUAL_VEHICLE_COUPLING_DURATION)
                                       })

    ET.SubElement(plan, "leg", attrib={"mode": "walk"})

    ET.SubElement(plan, "act", attrib={"type": "order_completed",
                                       "link": f"{plan_data["destination_hub_id"]}-{plan_data["unloading_region"]}",
                                       "start_time": earliest_arrival_time_matsim,
                                       "x": str(plan_data["destination_coords"].x),
                                       "y": str(plan_data["destination_coords"].y),
                                       })

    return earliest_arrival_time, min_route_eta

def add_non_hub_order(plan, plan_data, sim_start_date, timestep_size):
    start_time = plan_data["sim_start_timestamp"].replace(second=0, microsecond=0) + timedelta(minutes=1)
    start_time_matsim = timestamp_to_matsim_time(start_time, sim_start_date)

    charge_time_extension = timestep_size  # MATSim only charges between the given timestamps, to charge enough on more timestep is required

    standard_charging_interaction_time = (
            timestep_size +  # leave spawn link (always one ts)
            AUX_LINK_TRAVEL_TIME + CHARGER_PLUGGING_DURATION +  # hub arrival, drive to charger and plug
            AUX_LINK_TRAVEL_TIME + 2 * timestep_size + charge_time_extension +  # time if vehicle drive on completion link afterwards
            0) # FUMMELFAKTOR

    intermediate_charging_interaction_time = (AUX_LINK_TRAVEL_TIME + CHARGER_PLUGGING_DURATION +  # hub arrival, drive to charger and plug
                                              AUX_LINK_TRAVEL_TIME + 2 * timestep_size + charge_time_extension +  # leave hub to highway
                                              3 * timestep_size)  # FUMMELFAKTOR

    relevant_charging_stops = [stop for stop in plan_data["stops"] if
                               stop.get("break_type") in ["charging required", "break required"]]
    num_intermediate_stops = len(relevant_charging_stops) - 1
    charging_interaction_time = (
            standard_charging_interaction_time + (num_intermediate_stops * intermediate_charging_interaction_time))

    # Highway entry includes first-leg driving and all pre-highway stops.
    # Subtract that elapsed time before applying XML departure rounding.
    pre_simulation_seconds = (
        plan_data["sim_start_timestamp"] - plan_data["timestamp"]
    ).total_seconds()
    simulated_route_time = round_to_timestep_seconds(
        plan_data["travel_time"] - pre_simulation_seconds,
        timestep_size,
    )

    earliest_arrival_time = start_time + timedelta(seconds=(simulated_route_time + charging_interaction_time))
    min_route_eta = plan_data["timestamp"] + timedelta(seconds=plan_data["travel_time_route"])
    min_route_eta = round_timestamp_up_to_timestep(min_route_eta, sim_start_date, timestep_size)
    earliest_arrival_time_matsim = timestamp_to_matsim_time(earliest_arrival_time, sim_start_date)

    ET.SubElement(plan, "act", attrib={"type": "order_issued",
                                       "link": f"{plan_data["sim_start_hub_id"]}-coupling",
                                       "end_time": start_time_matsim
                                       })

    ET.SubElement(plan, "leg", attrib={"mode": "car"})

    for charging_stop in relevant_charging_stops:
        stop_duration = round_to_timestep_seconds(charging_stop["stop_duration"], timestep_size)
        ET.SubElement(plan, "act", attrib={"type": "charger_plugging",  # during waiting the vehicle can charge
                                           "link": f"{charging_stop["hub_id"]}-decoupling_charging_parking",
                                           "max_dur": seconds_to_matsim_duration(CHARGER_PLUGGING_DURATION)})
        # Include one extra timestep because MATSim charges only between start and end.
        ET.SubElement(plan, "act", attrib={"type": "wait_for_charge",  # during waiting the vehicle can charge
                                           "link": f"{charging_stop["hub_id"]}-decoupling_charging_parking",
                                           "max_dur": seconds_to_matsim_duration(stop_duration + charge_time_extension)})
        ET.SubElement(plan, "leg", attrib={"mode": "car"})

    # Keep the vehicle in the plan until the estimated arrival after the final charge.
    last_charging_stop = relevant_charging_stops[-1]
    travel_time_after_last_charge = round_to_timestep_seconds(plan_data['travel_time'] - last_charging_stop["departure_time"], timestep_size)

    ET.SubElement(plan, "act", attrib={"type": "order_completion",  # no driving simulation for last manual/L5 leg
                                       "link": f"{last_charging_stop['hub_id']}-order_completion_link",
                                       "max_dur": seconds_to_matsim_duration(travel_time_after_last_charge)})

    ET.SubElement(plan, "leg", attrib={"mode": "car"})

    ET.SubElement(plan, "act", attrib={"type": "order_completed",
                                       "link": f"{last_charging_stop['hub_id']}-order_completion_link",
                                       "start_time": earliest_arrival_time_matsim,
                                       })

    return earliest_arrival_time, min_route_eta


def add_postprocessing_order_eta(plan_data, sim_start_date, timestep_size):
    eta = plan_data["timestamp"] + timedelta(seconds=plan_data["travel_time"])
    eta = round_timestamp_up_to_timestep(eta, sim_start_date, timestep_size)
    min_route_eta = plan_data["timestamp"] + timedelta(seconds=plan_data["travel_time_route"])
    min_route_eta = round_timestamp_up_to_timestep(min_route_eta, sim_start_date, timestep_size)
    return eta, min_route_eta


def generate_input_plan_xml(scenario_data):
    """
    Convert prepared freight orders into input_plan.xml.

    :param scenario_data: Scenario with order Parquet inputs and simulation timing settings.
    """
    filename = Path(scenario_data.paths["input"], "input_plan.xml")
    input_plan_root = ET.Element("population")

    # hub order data
    hub_orders = gpd.read_parquet(Path(scenario_data.paths["input"], "hub_orders.parquet"))
    # convert to MATSim CRS
    hub_orders = hub_orders.to_crs(MATSIM_CRS)
    hub_orders["destination_coords"] = gpd.GeoSeries(hub_orders["destination_coords"], crs=GEODETIC_SYSTEM).to_crs(MATSIM_CRS)

    # non-hub order data
    non_hub_orders = pd.read_parquet(Path(scenario_data.paths["input"], "non_hub_orders.parquet"))
    postprocessing_orders = pd.read_parquet(Path(scenario_data.paths["input"], "postprocessing_orders.parquet"))
    eta_tracker = []

    for idx, order in hub_orders.iterrows():
        id = order["order_id"]
        person = ET.SubElement(input_plan_root, "person", attrib={"id": id, "employed": "no"})
        plan = ET.SubElement(person, "plan", attrib={"selected": "yes"})
        eta, min_route_eta = add_hub_order(
            plan,
            order,
            scenario_data.start_date,
            scenario_data.fleet_simulation_params['timestep_size'],
        )
        eta_tracker.append((id, eta, min_route_eta))

    for idx, non_hub_order in non_hub_orders.iterrows():
        id = non_hub_order["order_id"]
        person = ET.SubElement(input_plan_root, "person", attrib={"id": id, "employed": "no"})
        plan = ET.SubElement(person, "plan", attrib={"selected": "yes"})
        eta, min_route_eta = add_non_hub_order(
            plan,
            non_hub_order,
            scenario_data.start_date,
            scenario_data.fleet_simulation_params['timestep_size'],
        )
        eta_tracker.append((id, eta, min_route_eta))

    for idx, postprocessing_order in postprocessing_orders.iterrows():
        id = postprocessing_order["order_id"]
        eta, min_route_eta = add_postprocessing_order_eta(
            postprocessing_order,
            scenario_data.start_date,
            scenario_data.fleet_simulation_params['timestep_size'],
        )
        eta_tracker.append((id, eta, min_route_eta))

    eta_df = pd.DataFrame(eta_tracker, columns=["order_id", "eta", "min_route_eta"])
    eta_df.to_parquet(Path(scenario_data.paths["input"], "eta_tracker.parquet"))

    ET.indent(input_plan_root, space="    ", level=0)  # print pretty
    with open(filename, "w") as file:
        file.write(f'<?xml version="1.0" encoding="UTF-8"?>\n' +
                   f'<!DOCTYPE population SYSTEM "http://www.matsim.org/files/dtd/population_v5.dtd">\n' +
                   f'<!--charger network {scenario_data.network_id}, scenario {scenario_data.scenario_id}, ' +
                   f'created on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}-->\n')
        file.write(ET.tostring(input_plan_root, encoding="unicode", method="xml"))
        file.close()


# --- TRAVEL TIME CALCULATION ---
def generate_travel_times_csv(scenario_data):
    # read in the graphml file
    """
    Write fixed network, hub connector, and regional-leg travel times for MATSim.

    :param scenario_data: Scenario providing the hub graph, runtime, and input directory.
    """
    hub_graph = get_osmnx_graph(scenario_data.network_data.paths["hub_network"])
    regional_legs = get_regional_legs(scenario_data, MATSIM_CRS)

    link_data = []

    # travel times on normal links
    for u, v, key, data in hub_graph.edges(keys=True, data=True):
        travel_time = data["travel_time"]
        travel_time_data = {"linkId": f"{u}-{v}", "0": int(travel_time)}
        link_data.append(travel_time_data)

    # travel times at proxy links
    for node_id, data in hub_graph.nodes(data=True):
        hub_id = data["hub_id"]
        # add data of proxy links
        link_data.append({"linkId": f"{hub_id}-decoupling_charging_parking", "0": int(AUX_LINK_TRAVEL_TIME)})
        link_data.append({"linkId": f"{hub_id}-coupling", "0": int(AUX_LINK_TRAVEL_TIME)})

    # travel times at regional leg links
    for idx, leg in regional_legs.iterrows():
        travel_time = leg["travel_time"]
        link_data.append({"linkId": f"{leg["origin_id"]}-{leg["destination_id"]}", "0": travel_time})

    travel_times_df = pd.DataFrame(link_data)

    # Use the same travel times at the two MATSim time boundaries.
    sim_duration = (scenario_data.end_date - scenario_data.start_date).total_seconds()

    travel_times_df[str(sim_duration)] = travel_times_df["0"]

    travel_times_df.to_csv(os.path.join(scenario_data.paths["input"], "link_travel_times.csv.gz"),
                           index=False, compression='gzip', sep=";", encoding='utf-8')



if __name__ == "__main__":
    from eathlete.utils.access import get_scenario_data

    scn_data = get_scenario_data("s-t01")
    generate_input_plan_xml(scn_data)
    generate_travel_times_csv(scn_data)
