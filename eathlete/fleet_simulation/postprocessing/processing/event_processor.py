"""Translate MATSim events into scenario tracking records."""

import re
import sys

from eathlete.fleet_simulation.postprocessing.models import RawScenarioStats
from eathlete.fleet_simulation.params import AUX_LINK_TRAVEL_TIME, PICKUP_DROPOFF_DURATION, FACTOR_KWH_TO_JOULE


def parse_link(link: str) -> tuple[str, str]:
    """Split a MATSim link ID into endpoints, allowing for hyphens in hub IDs."""
    split_link = link.split('-')

    match split_link:
        case [id1, id2]:
            return id1, id2
        case [p1, p2, p3, p4]:
            potential_hub_id_1 = f"{p1}-{p2}-{p3}"
            potential_hub_id_2 = f"{p2}-{p3}-{p4}"

            if is_hub_id(potential_hub_id_1):
                return potential_hub_id_1, p4
            elif is_hub_id(potential_hub_id_2):
                return p1, potential_hub_id_2
    print(f"Weird link: {link}", file=sys.stderr)
    print(split_link, file=sys.stderr)
    return "", ""


def is_hub_id(id: str):
    split_id = id.split('-')

    match split_id:
        case [p1, p2, p3]:
            return p1.isalpha() and p2.isalpha() and p3.isnumeric()
        case _:
            return False


def is_osm_id(id: str):
    return id.isnumeric()


def parse_float(value) -> float | None:
    """Convert a supplied event value to float and preserve missing values."""
    return float(value) if value is not None else None


class EventProcessor:
    """Dispatch MATSim events and update mutable scenario statistics."""
    def __init__(self, stats: RawScenarioStats):
        self.stats = stats
        self.timestep_size = self.stats.scenario_data.fleet_simulation_params['timestep_size']
        self.link_cache = {}
        self.event_handlers = {
            'actend': self.process_actend,
            'actstart': self.process_actstart,
            'departure': self.process_departure,
            'entered link': self.process_entered_link,
            'left link': self.process_left_link,
            'dvrptaskstarted': self.process_dvrp_task_started,
            'dvrptaskended': self.process_dvrp_task_ended,
            'passenger picked up': self.process_trailer_pickup,
            'passenger dropped off': self.process_trailer_dropoff,
            'charging_start': self.process_charging_start,
            'charging_end': self.process_charging_end,
            'drivingenergyconsumption': self.process_driving_energy_consumption,
            'energy_charged': self.process_energy_charged,
            'missing_energy': self.process_missing_energy,
            'queued_at_charger': self.process_queued_at_charger,
            'passengerrequest scheduled': self.process_passengerrequest,
        }

    def parse_link_cached(self, link: str) -> tuple[str, str, bool, bool]:
        """Return cached endpoints and flags for hub and OSM links."""
        cached = self.link_cache.get(link)
        if cached is not None:
            return cached

        id1, id2 = parse_link(link)
        result = (id1, id2, is_hub_id(id1), is_osm_id(id1) and is_osm_id(id2))
        self.link_cache[link] = result
        return result

    def process_event(self, event):
        """Dispatch an XML element or event mapping by its case-normalized type."""
        event_data = getattr(event, 'attrib', event)
        event_type = event_data.get('type', '').lower()

        handler = self.event_handlers.get(event_type)
        if handler is not None:
            handler(event_data)

    def process_actend(self, event_data):
        """Record order releases, initial parking, and manual trailer transfers."""
        act_type = event_data.get('actType')
        if act_type not in {
            "BeforeVrpSchedule",
            "order_issued",
            "trailer_drop_off_mv",
            "trailer_pick_up_mv",
        }:
            return

        link = event_data['link']
        id1, id2, _, _ = self.parse_link_cached(link)
        order_id = event_data.get('person')
        timestamp = parse_float(event_data.get('time'))

        # Count vehicles already parked before routing begins.
        if act_type == "BeforeVrpSchedule":
            self.stats.hub_parking_spots[id1].append((timestamp, 1, 0, 0))

        if act_type == 'order_issued':
            if order_id.startswith('hub_order'):
                self.stats.order_tracking.append((timestamp, order_id, 'regional_leg_departure', link, "regional_truck"))
            else:
                self.stats.order_tracking.append((timestamp, order_id, 'highway_entering', id1, order_id))
                self.stats.vehicle_tracking[order_id].append((timestamp, id1, "highway_entering", None))  # SoC not available for this event
        if act_type == "trailer_drop_off_mv":
            self.stats.order_tracking.append((timestamp, order_id, 'trailer_dropped_off_mv', id1, "regional_truck"))
            self.stats.hub_parking_spots[id1].append((timestamp, 0, 0, 1))
            self.stats.order_locations[order_id] = id1
        if act_type == "trailer_pick_up_mv":
            self.stats.order_tracking.append((timestamp, order_id, 'trailer_picked_up_mv', id1, "regional_truck"))
            self.stats.hub_parking_spots[id1].append((timestamp, 0, 0, -1))

    def process_actstart(self, event_data):
        """Record order completions and the start of manual trailer drop-off."""
        act_type = event_data.get('actType')
        if act_type not in {'order_completed', 'trailer_drop_off_mv'}:
            return

        order_id = event_data.get('person')
        timestamp = parse_float(event_data.get('time'))
        link = event_data['link']
        id1, id2, _, _ = self.parse_link_cached(link)

        if act_type == 'order_completed':
            if order_id.startswith('hub_order'):
                self.stats.order_tracking.append((timestamp, order_id, 'regional_leg_arrival', link, "regional_truck"))
            else:
                self.stats.order_tracking.append((timestamp, order_id, 'non_hub_order_arrival', None, order_id))
                self.stats.vehicle_tracking[order_id].append((timestamp, None, "order_completed", None))  # SoC and location not available for this event

        elif act_type == 'trailer_drop_off_mv':
            self.stats.order_tracking.append((timestamp, order_id, 'regional_leg_hub_arrival', id1, "regional_truck"))
            self.stats.hub_parking_spots[id1].append((timestamp, 0, 1, 0))

    def process_entered_link(self, event: dict) -> None:
        id1, id2, id1_is_hub, is_osm_edge = self.parse_link_cached(event['link'])
        vehicle_id = event.get('vehicle')
        time = parse_float(event.get('time'))

        if is_osm_edge:
            edge = (id1, id2)
            self.stats.edge_usage[edge] = self.stats.edge_usage.get(edge, 0) + 1

        if id1_is_hub and id2 == 'decoupling_charging_parking':
            self.stats.hub_total_arrivals[id1] += 1
            self.stats.hub_parking_spots[id1].append((time, 1, 0, 0))

            order_id = self.stats.vehicle_order_mapping[vehicle_id]
            arrival_time = time - AUX_LINK_TRAVEL_TIME
            if order_id is not None:  # Relocations carry no order.
                self.stats.order_tracking.append((arrival_time, order_id, "hub_arrival", id1, vehicle_id))

            if not vehicle_id.startswith('h2h_truck'):  # process non-hub orders
                self.stats.order_tracking.append((arrival_time, vehicle_id, "hub_arrival", id1, vehicle_id))

        if id1_is_hub and id2 == 'order_completion_link':
            # non-hub orders leave at hub ID node after parking
            self.stats.order_tracking.append((time, vehicle_id, "hub_departure", id1, vehicle_id))
            self.stats.vehicle_tracking[vehicle_id].append((time, id1, "hub_departure", None))
            self.stats.hub_energy_storage[id1].append((time, 90, vehicle_id, 'remove_vehicle', None))

    def process_left_link(self, event: dict) -> None:
        link = event['link']
        vehicle_id = event['vehicle']
        if vehicle_id.startswith('h2h_truck') and self.parse_link_cached(link)[3]:
            # Energy events can arrive after the truck has already entered the hub.
            distance_km = self.stats.edge_dict[link]['length'] / 1000
            stats = self.stats.vehicle_stats[vehicle_id]
            stats[1] += distance_km
            if self.stats.vehicle_order_mapping[vehicle_id] is not None:
                stats[2] += distance_km
            else:
                stats[3] += distance_km
            return

        if not (link.endswith('-decoupling_charging_parking') or link.endswith('-coupling')):
            return

        id1, id2, id1_is_hub, _ = self.parse_link_cached(link)
        time = parse_float(event.get('time'))

        # left parking
        if id1_is_hub and id2 == 'decoupling_charging_parking':
            self.stats.hub_parking_spots[id1].append((time, -1, 0, 0))

        # left hub
        if id1_is_hub and id2 == 'coupling':
            if vehicle_id.startswith('h2h_truck'):
                order_id = self.stats.vehicle_order_mapping[vehicle_id]
                if order_id is not None:  # Relocations carry no order.
                    self.stats.hub_l4_loaded_departures[id1] += 1
                    self.stats.order_tracking.append((time, order_id, "hub_departure", id1, vehicle_id))
            else:
                # vehicle_id = order_id for non h2h vehicles/orders
                self.stats.order_tracking.append((time, vehicle_id, "hub_departure", id1, vehicle_id))

    def process_dvrp_task_started(self, event: dict) -> None:
        dvrp_type = event.get('taskType')
        if dvrp_type not in {'PICKUP', 'STAY', 'DRIVE_TO_CHARGER'}:
            return

        id1, id2, _, _ = self.parse_link_cached(event['link'])
        vehicle_id = str(event.get('dvrpVehicle'))
        time = parse_float(event.get('time'))

        match dvrp_type:
            case 'PICKUP':
                if event.get('dvrpMode') == 'taxi':
                    self.stats.hub_parking_spots[id1].append((time, 0, -1, 0))
                self.stats.vehicle_tracking[vehicle_id].append((time, id1, "order_pickup", None))  # SoC not available for this event
                self.stats.hub_energy_storage[id1].append((time, 70, vehicle_id, 'none', None))

            case 'STAY':
                self.stats.vehicle_tracking[vehicle_id].append((time, id1, "idle_start", None))  # SoC not available for this event
                self.stats.hub_energy_storage[id1].append((time, 10, vehicle_id, 'idle', None))
                self.stats.active_vehicle_stats.append((time, -1))

            case 'DRIVE_TO_CHARGER':
                self.stats.vehicle_tracking[vehicle_id].append((time, id1, "relocation_start", None))  # SoC not available for this event
                self.stats.hub_energy_storage[id1].append((time, 80, vehicle_id, 'none', None))

    def process_dvrp_task_ended(self, event: dict) -> None:
        dvrp_type = event.get('taskType')
        if dvrp_type not in {'DROPOFF', 'STAY', 'DRIVE_TO_CHARGER', 'PICKUP'}:
            return

        id1, id2, _, _ = self.parse_link_cached(event['link'])
        vehicle_id = str(event.get('dvrpVehicle'))
        time = parse_float(event.get('time'))

        match dvrp_type:
            case 'DROPOFF':
                if event.get('dvrpMode') == 'taxi':
                    self.stats.hub_parking_spots[id1].append((time, 0, 1, 0))
                self.stats.vehicle_tracking[vehicle_id].append((time, id1, "order_dropoff", None))  # SoC not available for this event
            case 'STAY':
                self.stats.vehicle_tracking[vehicle_id].append((time, id1, "idle_end", None))  # SoC not available for this event
                self.stats.hub_energy_storage[id1].append((time, 60, vehicle_id, 'none', None))
                self.stats.active_vehicle_stats.append((time, 1))
            case 'DRIVE_TO_CHARGER':
                self.stats.vehicle_tracking[vehicle_id].append((time, id1, "relocation_end", None))  # SoC not available for this event
            case 'PICKUP':
                # left charging queue
                request_time = self.stats.scheduled_pickups.get(vehicle_id, None)
                if request_time is not None:
                    pickup_delay = time - request_time - 2 * self.timestep_size - AUX_LINK_TRAVEL_TIME - PICKUP_DROPOFF_DURATION
                    if pickup_delay > 0:
                        self.stats.hub_pickup_delay[id1].append((time, time - pickup_delay))
                    del self.stats.scheduled_pickups[vehicle_id]
                else:
                    self.stats.hub_pickup_delay[id1].append((time, 0))

    def process_charging_start(self, event: dict) -> None:
        vehicle_id = str(event.get('vehicle'))
        time = parse_float(event.get('time'))
        position = event.get('charger').removesuffix("-plugs")
        soc = parse_float(event.get('charge'))

        # log charging events for vehicles
        self.stats.vehicle_tracking[vehicle_id].append((time, position, "start_charging", soc))
        self.stats.hub_energy_storage[position].append((time, 30, vehicle_id, 'charging', soc))
        # if the charging process starts, the vehicle is moved out of the queue
        self.stats.hub_charging_points[position].append((time, 1, -1))  # (time, charger occupation change, queue change)

        # track occupied parking spots, charging vehicles are excluded
        self.stats.hub_parking_spots[position].append((time, -1, 0, 0))

        # left charging queue
        queue_time = self.stats.hub_charging_queue_arrival[position].get(vehicle_id, None)
        if queue_time is not None:
            self.stats.hub_charging_delays[position].append((time, time - queue_time))
            del self.stats.hub_charging_queue_arrival[position][vehicle_id]
        else:
            self.stats.hub_charging_delays[position].append((time, 0))

        if not vehicle_id.startswith("h2h_truck"):
            self.stats.order_tracking.append((time, vehicle_id, 'charging_start', position, vehicle_id))

    def process_charging_end(self, event: dict) -> None:
        vehicle_id = str(event.get('vehicle'))
        time = parse_float(event.get('time'))
        position = event.get('charger').removesuffix("-plugs")
        soc = parse_float(event.get('charge'))

        # log charging events for vehicles
        self.stats.vehicle_tracking[vehicle_id].append((time, position, "end_charging", soc))
        self.stats.hub_energy_storage[position].append((time, 50, vehicle_id, 'none', soc))
        self.stats.hub_charging_points[position].append((time, -1, 0))

        # track occupied parking spots, charging vehicles are excluded
        self.stats.hub_parking_spots[position].append((time, 1, 0, 0))

        if not vehicle_id.startswith("h2h_truck"):
            self.stats.order_tracking.append((time, vehicle_id, 'charging_end', position, vehicle_id))

    def process_driving_energy_consumption(self, event: dict) -> None:
        link_id = event.get('link')
        id1, id2, id1_is_hub, is_osm_edge = self.parse_link_cached(link_id)
        vehicle_id = str(event.get('vehicle'))
        soc = parse_float(event.get('endCharge'))
        energy_consumption = parse_float(event.get('energy'))

        time = parse_float(event.get('time'))

        if id1_is_hub and id2 == "coupling":
            departure_time = time + PICKUP_DROPOFF_DURATION + self.timestep_size
            self.stats.vehicle_tracking[vehicle_id].append((departure_time, id1, 'hub_departure', soc))
            self.stats.hub_energy_storage[id1].append((departure_time, 90, vehicle_id, 'remove_vehicle', soc))
        elif id1_is_hub and id2 == "decoupling_charging_parking":
            arrival_time = (time - self.stats.scenario_data.fleet_simulation_params['timestep_size']  # energy consumption is logged always one timestep after leaving the respective link
                            - AUX_LINK_TRAVEL_TIME)  # arrival happens at begin of link
            self.stats.vehicle_tracking[vehicle_id].append((arrival_time, id1, 'hub_arrival', soc))
            self.stats.hub_energy_storage[id1].append((arrival_time, 0, vehicle_id, 'none', soc))

        # vehicle stats
        elif is_osm_edge:
            # track only inter hub movements here, assumption: no energy consumption in hubs
            edge = self.stats.edge_dict[link_id]
            energy_kwh = energy_consumption / FACTOR_KWH_TO_JOULE
            stats = self.stats.vehicle_stats[vehicle_id]
            stats[0] += energy_kwh

            if not vehicle_id.startswith("h2h_truck"):
                distance_km = edge["length"] / 1000
                stats[1] += distance_km
                edge_energy_loaded = edge["energy_consumption_loaded"]
                edge_energy_unloaded = edge["energy_consumption_unloaded"]
                if abs(energy_kwh - edge_energy_loaded) < abs(energy_kwh - edge_energy_unloaded):
                    stats[2] += distance_km
                else:
                    stats[3] += distance_km

    def process_trailer_pickup(self, event: dict) -> None:
        order_id = event.get('person')
        timestamp = parse_float(event.get('time'))
        vehicle_id = event.get('vehicle')
        self.stats.vehicle_order_mapping[vehicle_id] = order_id
        self.stats.order_tracking.append((timestamp, order_id, "trailer_picked_up_av", None, vehicle_id))

    def process_trailer_dropoff(self, event: dict) -> None:
        order_id = event.get('person')
        timestamp = parse_float(event.get('time'))
        vehicle_id = event.get('vehicle')
        if self.stats.vehicle_order_mapping.get(vehicle_id) == order_id:
            self.stats.vehicle_order_mapping[vehicle_id] = None
        self.stats.order_tracking.append((timestamp, order_id, "trailer_dropped_off_av", None, vehicle_id))

    def process_energy_charged(self, event: dict) -> None:
        hub_id = event.get('charger').rsplit("-", 1)[0]
        timestamp = parse_float(event.get('time'))
        energy_provided = parse_float(event.get('energy'))
        vehicle_id = str(event.get('vehicle'))
        end_charge = parse_float(event.get('soc', event.get('endCharge')))

        self.stats.hub_energy_provision[hub_id].append((timestamp, energy_provided))
        # Track SoC progression during charging at simulation timestep granularity.
        self.stats.hub_energy_storage[hub_id].append((timestamp, 40, vehicle_id, 'charging', end_charge))

    def process_missing_energy(self, event: dict) -> None:
        self.stats.missing_energy_events.append((
            parse_float(event['time']),
            event['vehicle'],
            event['link'],
            parse_float(event['energy'])
        ))

    def process_queued_at_charger(self, event: dict) -> None:
        id1, id2, _, _ = self.parse_link_cached(event['charger'])
        time = parse_float(event.get('time'))
        vehicle_id = event.get('vehicle')

        self.stats.hub_charging_points[id1].append((time, 0, 1))  # (time, charger occupation change, queue change)

        # charging queue delay tracking
        self.stats.hub_charging_queue_arrival[id1][vehicle_id] = time

        # vehicle tracking
        self.stats.vehicle_tracking[vehicle_id].append((time, id1, 'queued_at_charger', None))
        self.stats.hub_energy_storage[id1].append((time, 20, vehicle_id, 'queued', None))

        # manual/L5 order tracking
        if not vehicle_id.startswith("h2h_truck"):
            self.stats.order_tracking.append((time, vehicle_id, "queued_at_charger", id1, vehicle_id))

    def process_passengerrequest(self, event: dict) -> None:
        order_id = event.get('person')
        timestamp = parse_float(event.get('time'))
        vehicle_id = event.get('vehicle')
        self.stats.order_tracking.append((timestamp, order_id, "pickup_scheduled", None, vehicle_id))
        self.stats.scheduled_pickups[vehicle_id] = timestamp

    def process_departure(self, event: dict) -> None:
        mode = event.get('computationalRoutingMode')
        link = event['link']
        if mode != "walk" or not link.endswith('-coupling'):
            return

        timestamp = parse_float(event.get('time'))
        order_id = event.get('person')
        id1, id2, id1_is_hub, _ = self.parse_link_cached(link)
        if id1_is_hub and id2 == "coupling" and mode == "walk":
            self.stats.order_tracking.append((timestamp, order_id, "regional_leg_hub_departure", id1, "regional_truck"))
            self.stats.hub_parking_spots[id1].append((timestamp, 0, -1, 0))
