"""Normalize hub IDs and merge site data before import."""

from eathlete.preprocessing.parser.parser_03_deutschlandnetz import read_in_03_deutschlandnetz
from eathlete.preprocessing.parser.parser_04_BALM_parking_locations import read_in_04_balm_parking_locations
from eathlete.filepaths_config import HUB_NETWORK_DIR, HUB_LOCATION_CONFIG_DIR

import argparse
import pickle
import pandas as pd
from shapely.geometry import Point
from pathlib import Path


def _transform_string(s):
    """Normalize a site ID to the Deutschlandnetz format."""
    try:
        first_part, second_part = s.split('_')
        number_part = ''.join([c for c in first_part if c.isdigit()])[-2:]
        final_number = (number_part + second_part).zfill(6)
        return f"{first_part[:5]}-{final_number}"

    except ValueError:
        return s


def import_hub_locations(network_id, location_config_id="hlc-001", override_num_plugs=None, override_num_parking_spaces=None):
    """Merge hub capacity and parking location data for import."""
    hub_locations = read_in_03_deutschlandnetz()
    parking_locations = read_in_04_balm_parking_locations()
    parking_locations = parking_locations[["parkingRecordId", "numberOfSpaces", "longitude", "latitude"]]

    parking_locations["parkingRecordId"] = parking_locations["parkingRecordId"].apply(_transform_string)
    parking_locations = parking_locations.rename(columns={"parkingRecordId": "Kennung"})

    hub_locations = pd.merge(hub_locations, parking_locations, how='left', on="Kennung")

    hub_locations["id_related_facility"] = hub_locations["id_related_facility"].map(hub_locations["Kennung"])
    hub_locations = hub_locations.drop(columns=["ID"])
    hub_locations = hub_locations.rename(columns={"Kennung": "id",
                                                  "Name Rastanlage": "name",
                                                  "Bundesautobahn": "highway_id",
                                                  "numberOfSpaces": "num_truck_parking_spaces"})
    hub_locations = hub_locations.set_index("id")

    hub_loc_dicts = []
    network_config_dicts = []
    for hub_location in hub_locations.itertuples():
        num_plugs = override_num_plugs if override_num_plugs is not None else hub_location.num_charging_points
        num_parking_spaces = override_num_parking_spaces if override_num_parking_spaces is not None else hub_location.num_truck_parking_spaces
        hub_loc_dicts.append({
            "hub_id": hub_location.Index,
            "coords": Point(hub_location.longitude, hub_location.latitude),
        })
        network_config_dicts.append({
            "hub_id": hub_location.Index,
            "name": hub_location.name,
            "coords": Point(hub_location.longitude, hub_location.latitude),
            "grid_connection_power": hub_location.grid_connection_power_kVA,
            "num_plugs": num_plugs,
            "num_parking_spaces": num_parking_spaces,
            "id_related_facility": hub_location.id_related_facility
        })

    config_dir = Path(HUB_LOCATION_CONFIG_DIR, location_config_id)
    config_dir.mkdir(parents=True, exist_ok=True)

    network_dir = Path(HUB_NETWORK_DIR, network_id)
    network_dir.mkdir(parents=True, exist_ok=True)


    config_path = Path(config_dir, f"location_config.pkl")
    with open(config_path, "wb") as f:
        hub_locations = {location['hub_id']: location['coords'] for location in hub_loc_dicts}
        pickle.dump(hub_locations, f)

    network_path = Path(network_dir, "network_config.pkl")
    with open(network_path, "wb") as f:
        pickle.dump(network_config_dicts, f)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate hub location and network config pickle files.")
    parser.add_argument("--network-id", required=True)
    parser.add_argument("--location-config-id", default="hlc-001")
    parser.add_argument("--override-num-plugs", type=int)
    parser.add_argument("--override-num-parking-spaces", type=int)
    return parser


if __name__ == "__main__":
    args = _build_parser().parse_args()
    import_hub_locations(
        network_id=args.network_id,
        location_config_id=args.location_config_id,
        override_num_plugs=args.override_num_plugs,
        override_num_parking_spaces=args.override_num_parking_spaces,
    )
