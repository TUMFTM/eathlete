from eathlete.utils.parameterization import get_truck_size
from eathlete.utils.access import get_osmnx_graph
from eathlete.fleet_simulation.params import INITIAL_SOC
from eathlete.fleet_simulation.params import TESTING_MODE
from eathlete.preprocessing.config import SEED

from pathlib import Path
from datetime import datetime
from xml.etree import ElementTree as ET
import os
import numpy as np
import pandas as pd

np.random.seed(SEED)


def _calculate_initial_soc(order: pd.Series, battery_capacity: float) -> float:
    """Calculate the vehicle SOC after all charging before highway entry."""
    stops = order.get("stops")
    if stops is None:
        stops = []

    before_highway_charging = sum(
        float(stop.get("energy_charged") or 0.0)
        for stop in stops
        if isinstance(stop, dict) and stop.get("break_type") == "before_highway"
    )
    initial_energy = (
        float(battery_capacity)
        - float(order["ec_first_leg"])
        + before_highway_charging
    )

    tolerance = 1e-6
    if initial_energy < -tolerance or initial_energy > float(battery_capacity) + tolerance:
        order_id = order.get("order_id", "unknown")
        raise ValueError(
            f"Invalid initial battery energy for order {order_id}: "
            f"{initial_energy:.6f} kWh for a {battery_capacity} kWh battery "
            f"(first-leg consumption: {float(order['ec_first_leg']):.6f} kWh, "
            f"before-highway charging: {before_highway_charging:.6f} kWh)."
        )

    initial_energy = min(max(initial_energy, 0.0), float(battery_capacity))
    return initial_energy / float(battery_capacity)


def add_vehicle_type(root, type_name, battery_capacity, truck_len, truck_width, network_mode, **kwargs):
    vehicle_type = ET.SubElement(root, "vehicleType")
    vehicle_type.set("id", f"{type_name}_{battery_capacity}")

    capacity = ET.SubElement(vehicle_type, "capacity")
    capacity.set("seats", "1")
    capacity.set("standingRoomInPersons", "0")

    ET.SubElement(vehicle_type, "length").set("meter", truck_len)
    ET.SubElement(vehicle_type, "width").set("meter", truck_width)

    engine_information = ET.SubElement(vehicle_type, "engineInformation")
    attributes = ET.SubElement(engine_information, "attributes")

    attribute1 = ET.SubElement(attributes, "attribute")
    attribute1.set("name", "HbefaTechnology")
    attribute1.set("class", "java.lang.String")
    attribute1.text = "electricity"

    attribute2 = ET.SubElement(attributes, "attribute")
    attribute2.set("name", "chargerTypes")
    attribute2.set("class", "java.util.Collections$UnmodifiableCollection")
    attribute2.text = '["default"]'

    attribute3 = ET.SubElement(attributes, "attribute")
    attribute3.set("name", "energyCapacityInKWhOrLiters")
    attribute3.set("class", "java.lang.Double")
    attribute3.text = battery_capacity

    if network_mode == "car":
        attribute4 = ET.SubElement(attributes, "attribute")
        attribute4.set("name", "energyConsumptionType")
        attribute4.set("class", "java.lang.String")
        attribute4.text = kwargs["loading_type"]

    ET.SubElement(vehicle_type, "costInformation")
    ET.SubElement(vehicle_type, "passengerCarEquivalents").set("pce", "1.0")
    ET.SubElement(vehicle_type, "networkMode").set("networkMode", network_mode)
    ET.SubElement(vehicle_type, "flowEfficiencyFactor").set("factor", "1.0")

    return vehicle_type


def generate_evehicles_xml(scenario_data, *, include_completion_energy: bool = False):
    # set params
    """Write electric vehicle definitions for MATSim."""
    num_h2h_trucks = scenario_data.fleet_simulation_params["num_autonomous_trucks"]
    truck_len = str(get_truck_size()["truck_len"])
    truck_width = str(get_truck_size()["truck_width"])
    initial_soc_h2h_trucks = str(INITIAL_SOC)

    # input folder location
    filepath = os.path.join(scenario_data.paths["input"], "evehicles.xml")

    root = ET.Element("vehicleDefinitions")
    root.set("xmlns", "http://www.matsim.org/files/dtd")
    root.set("xmlns:xsi", "http://www.w3.org/2001/XMLSchema-instance")
    root.set("xsi:schemaLocation",
             "http://www.matsim.org/files/dtd http://www.matsim.org/files/dtd/vehicleDefinitions_v2.0.xsd")

    battery_capacity = str(int(scenario_data.truck_battery_capacity))
    # add h2h vehicle type
    add_vehicle_type(root, "h2h_truck", battery_capacity, truck_len, truck_width, "taxi")
    # add manual vehicle types
    add_vehicle_type(root, "manual_truck_loaded", battery_capacity, truck_len, truck_width,
                     network_mode="car", loading_type="loaded")
    add_vehicle_type(root, "manual_truck_unloaded", battery_capacity, truck_len, truck_width,
                     network_mode="car", loading_type="unloaded")
    # add L5 vehicle types
    add_vehicle_type(root, "l5_truck_loaded", battery_capacity, truck_len, truck_width,
                     network_mode="car", loading_type="loaded")
    add_vehicle_type(root, "l5_truck_unloaded", battery_capacity, truck_len, truck_width,
                     network_mode="car", loading_type="unloaded")

    # track vehicle IDs for postprocessing
    vehicles = []

    # add h2h trucks
    padding_len_h2h = len(str(num_h2h_trucks))
    for truck in range(num_h2h_trucks):
        truck_id = f"h2h_truck_{truck:0{padding_len_h2h}d}"
        vehicles.append((truck_id, INITIAL_SOC))

        vehicle = ET.SubElement(root, "vehicle",
                                attrib={"id": truck_id, "type": f"h2h_truck_{battery_capacity}"})
        attribute = ET.SubElement(ET.SubElement(vehicle, "attributes"), "attribute")
        attribute.set("name", "initialSoc")
        attribute.set("class", "java.lang.Double")
        attribute.text = initial_soc_h2h_trucks

    # add non-h2h trucks, all of these trucks are coupled to an order each
    order_data = pd.read_parquet(Path(scenario_data.paths["input"], "non_hub_orders.parquet"))
    padding_len_manual = len(str(len(order_data[order_data["transport_type"] == "manual"])))
    padding_len_l5 = len(str(len(order_data[order_data["transport_type"] == "l5"])))
    id_manual = 1
    id_l5 = 1
    for idx, order in order_data.iterrows():
        if order["transport_type"] == "manual":
            truck_id = f"{order["transport_type"]}_order_{id_manual:0{padding_len_manual}d}"
            id_manual += 1
        elif order["transport_type"] == "l5":
            truck_id = f"{order["transport_type"]}_order_{id_l5:0{padding_len_l5}d}"
            id_l5 += 1
        else:
            raise NotImplementedError

        initial_soc = _calculate_initial_soc(order, scenario_data.truck_battery_capacity)

        vehicles.append((truck_id, initial_soc))

        loading_type = "loaded" if order["loaded"] else "unloaded"
        vehicle = ET.SubElement(root, "vehicle",
                                attrib={"id": truck_id,
                                        "type": f"{order["transport_type"]}_truck_{loading_type}_{battery_capacity}"})
        attributes = ET.SubElement(vehicle, "attributes")
        attribute = ET.SubElement(attributes, "attribute")
        attribute.set("name", "initialSoc")
        attribute.set("class", "java.lang.Double")
        attribute.text = str(initial_soc)
        if include_completion_energy:
            last_stop = next(
                stop for stop in reversed(order["stops"])
                if stop["break_type"] in {"charging required", "break required"}
            )
            ET.SubElement(attributes, "attribute", name="completionHighwayEnergyKwh",
                          attrib={"class": "java.lang.Double"}).text = str(last_stop["remaining_highway_energy"])

    # store vehicle IDs on disk
    vehicles_df = pd.DataFrame(vehicles, columns=["vehicle_id", "initial_soc"])
    vehicles_df.to_parquet(Path(scenario_data.paths["input"], 'vehicles.parquet'))

    ET.indent(root, space="    ", level=0)  # print pretty
    with open(filepath, "w") as file:
        file.write(f'<?xml version="1.0" encoding="UTF-8"?>\n' +
                   f'<!--charger network {scenario_data.network_id}, scenario {scenario_data.scenario_id}, ' +
                   f'created on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}-->\n')
        file.write(ET.tostring(root, encoding="unicode", method="xml"))
        file.close()


def _allocate_initial_trucks(hub_ids, departures, fleet_size):
    """Allocate the exact fleet proportionally, using largest remainders and hub-ID ties."""
    weights = {hub_id: int(departures.get(hub_id, 0)) for hub_id in sorted(set(hub_ids))}
    total = sum(weights.values())
    if total == 0:
        return None
    allocation = {}
    remainders = {}
    for hub_id, weight in weights.items():
        allocation[hub_id], remainders[hub_id] = divmod(fleet_size * weight, total)
    remaining = fleet_size - sum(allocation.values())
    for hub_id in sorted(weights, key=lambda hub_id: (-remainders[hub_id], hub_id))[:remaining]:
        allocation[hub_id] += 1
    return allocation


def generate_dvrp_vehicles_xml(scenario_data):
    # DVRP vehicles are only h2h trucks, all other trucks are not routed dynamically
    """Write fleet definitions for dynamic vehicle routing in MATSim."""
    filepath = os.path.join(scenario_data.paths["input"], "dvrp_vehicles.xml")
    # query scenario data
    num_h2h_trucks = scenario_data.fleet_simulation_params["num_autonomous_trucks"]

    # get initial distribution of tractors to hubs
    hub_graph = get_osmnx_graph(scenario_data.network_data.paths["hub_network"])
    hub_ids = [data['hub_id'] for node_id, data in hub_graph.nodes(data=True)]
    # for test cases, all trucks start at the same hub
    test_placement_override = scenario_data.mode == TESTING_MODE and scenario_data.scenario_id != "s-t09"
    if test_placement_override:
        hub_ids = ['DE-NW-000037']
    link_names = [hub_id + "-decoupling_charging_parking" for hub_id in hub_ids]
    departures = scenario_data.opt_params.get("initial_hub_departures")
    allocation = (
        _allocate_initial_trucks(hub_ids, departures, num_h2h_trucks)
        if departures is not None and not test_placement_override else None
    )
    if allocation is None:
        start_links = np.random.choice(link_names, size=num_h2h_trucks, replace=True)
    else:
        start_links = [
            hub_id + "-decoupling_charging_parking"
            for hub_id, count in allocation.items() for _ in range(count)
        ]

    root = ET.Element("vehicles")
    padding_len = len(str(num_h2h_trucks))
    for truck in range(num_h2h_trucks):
        truck_id = f"h2h_truck_{truck:0{padding_len}d}"
        ET.SubElement(root, "vehicle",
                      attrib={"id": truck_id,
                              "start_link": start_links[truck],
                              "t_0": "0.0",  # all tractors are available throughout the simulation
                              "t_1": str((scenario_data.end_date - scenario_data.start_date).total_seconds()),
                              "capacity": "1"})

    ET.indent(root, space="    ", level=0)  # print pretty
    with open(filepath, "w") as file:
        file.write(f'<?xml version="1.0" encoding="UTF-8"?>\n' +
                   f'<!DOCTYPE vehicles SYSTEM "http://matsim.org/files/dtd/dvrp_vehicles_v1.dtd">\n' +
                   f'<!--charger network {scenario_data.network_id}, scenario {scenario_data.scenario_id}, ' +
                   f'created on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}-->\n')
        file.write(ET.tostring(root, encoding="unicode", method="xml"))
        file.close()

