from eathlete.preprocessing.config import SEED, GEODETIC_SYSTEM, QUEUE_TEST_SCENARIOS
from eathlete.preprocessing.parser.parser_01_nuts_geodata import read_in_01_nuts_geodata
from eathlete.fleet_simulation.params import TESTING_MODE
from eathlete.utils.sql import query_df_from_db
from eathlete.filepaths_config import DATA_DIR
from eathlete.utils.schemas import ScenarioData
from eathlete.utils.parameterization import get_cost_params, get_trailer_switching_time

import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path


def _planned_public_charging_energy(stops) -> float:
    return sum(
        stop["energy_charged"]
        if stop["break_type"] in {"before_highway", "after_highway"}
        else stop["energy_consumed"]
        for stop in stops or []
    )


def _boundary_public_charging_energy(stops) -> float:
    if not isinstance(stops, (list, tuple, np.ndarray)):
        return 0.0
    return sum(
        float(stop.get("energy_charged") or 0.0)
        for stop in stops
        if isinstance(stop, dict)
        and stop.get("break_type") in {"before_highway", "after_highway"}
    )


class OrderGenerator:
    """Build hub-based and conventional orders from scheduled demand."""
    def __init__(self, scenario_data: ScenarioData, *, hub_network, route_data: pd.DataFrame,
                 charging_stops: pd.DataFrame, use_cached_data=False):
        self.scenario_data = scenario_data
        self.scenario_id = scenario_data.scenario_id
        self.use_cached_data = use_cached_data
        self.node_hub_mapping = {
            node_id: node_data["hub_id"]
            for node_id, node_data in hub_network.nodes(data=True)
        }
        self.cost_params = get_cost_params(reference_year=self.scenario_data.reference_year)

        self.conventional_charging_stop_data = charging_stops
        self.charging_option_data = self._get_charging_option_data(route_data)
        self.route_id_lookup = self.charging_option_data.set_index(
            ["loading_region", "unloading_region"]
        )["route_id"]
        self.conventional_route_data = self.charging_option_data[
            [
                "route_id",
                "len_route",
                "travel_time_route",
                "ec_total_loaded_kwh",
                "ec_total_unloaded_kwh",
            ]
        ]
        self.scheduled_orders = self._get_scheduled_orders()
        # generate directory for processed order data
        scenario_data.paths["input"].mkdir(parents=True, exist_ok=True)

    def generate_orders(self):
        """Join shared inputs and write orders for the configured scenario type."""
        if self.scenario_data.scenario_type == "hub":  # if at least one order is hub-based, this function is used
            self._generate_hub_orders()
        elif self.scenario_data.scenario_type == "manual":   # all orders have to be manual
            self._generate_non_hub_orders(driving_modality="manual")
        elif self.scenario_data.scenario_type == "autonomous":  # all orders have to be autonomous
            self._generate_non_hub_orders(driving_modality="l5")
        else:
            raise ValueError(f"Unknown scenario type: {self.scenario_data.scenario_type}")

    def _get_scheduled_orders(self):
        params = {"reference_year": int(self.scenario_data.reference_year),
                  "location_code": str(self.scenario_data.network_data.location_config.location_code),
                  "start_date": pd.Timestamp(self.scenario_data.start_date).to_pydatetime(),
                  "end_date": pd.Timestamp(self.scenario_data.end_date).to_pydatetime()}
        scheduled_orders = query_df_from_db(
            "query_scheduled_traffic_flow",
            cache_result=self.use_cached_data or (Path(DATA_DIR) / "prepared_inputs.json").is_file(),
            params=params,
        )
        assert len(scheduled_orders) > 0  # ensure that preprocessed data is available
        # Apply the transit filter before splitting orders by transport mode.
        if not self.scenario_data.include_transit_traffic:
            scheduled_orders = scheduled_orders[~scheduled_orders["trunc_start"]]
            scheduled_orders = scheduled_orders[~scheduled_orders["trunc_end"]]

        scheduled_orders = scheduled_orders[["timestamp", "loading_region", "unloading_region", "loaded"]]
        route_index = pd.MultiIndex.from_frame(scheduled_orders[["loading_region", "unloading_region"]])
        scheduled_orders["route_id"] = route_index.map(self.route_id_lookup)

        return scheduled_orders

    def _get_charging_option_data(self, route_data: pd.DataFrame):
        route_data["sim_start_osm_id"] = route_data["origin_osm_id"]
        route_data["sim_end_osm_id"] = route_data["destination_osm_id"]

        if self.scenario_data.scenario_type == "hub":
            route_data = self._add_route_costs(route_data)

        return route_data

    def _add_route_costs(self, route_data):
        cost_data = route_data.merge(
            self.conventional_charging_stop_data[
                ["route_id", "stops_loaded_manual", "travel_time_loaded_manual"]
            ],
            on="route_id",
        )

        distance_cost_per_km = (self.cost_params["truck_maintenance"][1] + self.cost_params["truck_tires"][1])
        driver_cost_per_h = self.cost_params["driver_salary"][1]
        private_energy_cost_per_kwh = self.cost_params["energy_private"][1]
        public_energy_cost_per_kwh = self.cost_params["energy_public"][1]
        system_delay_cost_per_h = self.cost_params["delay"]["system_delay_costs"][1]

        # determine manual costs
        public_energy = cost_data["stops_loaded_manual"].map(_planned_public_charging_energy)
        private_energy = cost_data["ec_total_loaded_kwh"] - public_energy
        planned_stop_time = cost_data["travel_time_loaded_manual"] - cost_data["travel_time_route"]
        cost_data["l0_cost_eur"] = (
            cost_data["len_route"] / 1000 * distance_cost_per_km
            + public_energy * public_energy_cost_per_kwh
            + private_energy * private_energy_cost_per_kwh
            + cost_data["travel_time_route"] / 3600 * driver_cost_per_h
            + planned_stop_time / 3600 * system_delay_cost_per_h
        )

        swap_points = query_df_from_db(
            "query_swap_points",
            cache_result=self.use_cached_data,
            params={"scenario_id": self.scenario_id},
        )[["route_id", "swap_points_loaded"]]
        l4_cost_data = cost_data.merge(swap_points, on="route_id")
        timestep_size = self.scenario_data.fleet_simulation_params["timestep_size"]
        switching_time = l4_cost_data["swap_points_loaded"].map(
            lambda points: get_trailer_switching_time(len(points or []), timestep_size)
        )
        l4_cost_data["l4_cost_eur"] = (
            (l4_cost_data["len_first_leg"] + l4_cost_data["len_main_leg"] + l4_cost_data["len_last_leg"]) / 1000 * distance_cost_per_km
            + (l4_cost_data["ec_first_leg_loaded_kwh"] + l4_cost_data["ec_last_leg_loaded_kwh"]) * private_energy_cost_per_kwh
            + l4_cost_data["ec_main_leg_loaded_kwh"] * public_energy_cost_per_kwh
            + (l4_cost_data["travel_time_first_leg"] + l4_cost_data["travel_time_last_leg"]) / 3600 * driver_cost_per_h
            + (switching_time / 3600) * system_delay_cost_per_h
        )

        route_data = route_data.merge(cost_data[["route_id", "l0_cost_eur"]], on="route_id")
        return route_data.merge(
            l4_cost_data[["route_id", "swap_points_loaded", "l4_cost_eur"]],
            on="route_id",
            how="left",
        )

    def _generate_non_hub_orders(self, driving_modality: str):
        orders = self.scheduled_orders.copy()
        orders['transport_type'] = driving_modality
        sim_orders, postprocessing_orders = self._process_non_hub_orders(orders, driving_modality)

        # store results locally
        sim_orders.to_parquet(Path(self.scenario_data.paths["input"], 'non_hub_orders.parquet'), engine='pyarrow')
        postprocessing_orders.to_parquet(Path(self.scenario_data.paths["input"],
                                              'postprocessing_orders.parquet'), engine='pyarrow')
        # add dummy hub order data file for simplified file handling
        hub_based_orders = gpd.GeoDataFrame(columns=['timestamp', 'loading_region', 'unloading_region', 'origin_hub_id',
                                                     'destination_hub_id', 'len_route', 'route_len_km',
                                                     'route_travel_time',
                                                     'transport_type', 'origin_osm_id', 'destination_osm_id',
                                                     'swap_points_loaded', 'origin_leg_distance', 'origin_leg_travel_time',
                                                     'origin_leg_energy_consumption_loaded',
                                                     'origin_leg_energy_consumption_unloaded', 'origin_coords',
                                                     'destination_leg_distance', 'destination_leg_travel_time',
                                                     'destination_leg_energy_consumption_loaded',
                                                     'destination_leg_energy_consumption_unloaded', 'destination_coords',
                                                     'order_id'],
                                            geometry="origin_coords", crs=GEODETIC_SYSTEM)
        hub_based_orders.to_parquet(Path(self.scenario_data.paths["input"], 'hub_orders.parquet'), engine='pyarrow')
        return

    def _generate_hub_orders(self):
        # integrate params that influence the orders;
        # separate orders between hub-based driving, normal driving with charging, and direct postprocessing
        print("Preprocessing hub orders...")
        # Original empty demand is excluded from L4; balancing is calculated separately.
        orders = self.scheduled_orders.loc[self.scheduled_orders["loaded"]].copy()

        route_columns = {
            "origin_osm_id": "origin_osm_id",
            "destination_osm_id": "destination_osm_id",
            "origin_hub_id": "origin_hub_id",
            "destination_hub_id": "destination_hub_id",
            "len_first_leg": "origin_leg_distance",
            "travel_time_first_leg": "origin_leg_travel_time",
            "ec_first_leg_loaded_kwh": "origin_leg_energy_consumption_loaded",
            "ec_first_leg_unloaded_kwh": "origin_leg_energy_consumption_unloaded",
            "len_last_leg": "destination_leg_distance",
            "travel_time_last_leg": "destination_leg_travel_time",
            "ec_last_leg_loaded_kwh": "destination_leg_energy_consumption_loaded",
            "ec_last_leg_unloaded_kwh": "destination_leg_energy_consumption_unloaded",
            "travel_time_main_leg": "route_travel_time",
            "ec_main_leg_loaded_kwh": "hub_route_energy_loaded_kwh",
            "ec_main_leg_unloaded_kwh": "hub_route_energy_unloaded_kwh",
            "len_main_leg": "route_len_km",
        }
        hub_route_data = self.charging_option_data[
            [
                "route_id",
                "loading_region",
                "unloading_region",
                "len_route",
                "swap_points_loaded",
                "l0_cost_eur",
                "l4_cost_eur",
                *route_columns,
            ]
        ].rename(columns=route_columns)
        hub_route_data["route_len_km"] /= 1000
        orders = orders.merge(
            hub_route_data,
            on=["route_id", "loading_region", "unloading_region"],
            how="left",
        )

        nuts_data = read_in_01_nuts_geodata(
            reference_year=self.scenario_data.reference_year,
            return_type="df",
        ).set_index("nuts_code")
        orders["origin_coords"] = orders["loading_region"].map(nuts_data["centroid_coords"])
        orders["destination_coords"] = orders["unloading_region"].map(nuts_data["centroid_coords"])

        order_cost_comparison = orders.loc[
            orders["loaded"],
            [
                "timestamp", "route_id", "loading_region", "unloading_region", "len_route",
                "l0_cost_eur", "l4_cost_eur",
            ],
        ].copy()
        order_cost_comparison["p10_route_length_km"] = order_cost_comparison.pop("len_route") / 1000
        order_cost_comparison.to_parquet(
            Path(self.scenario_data.paths["input"], "order_cost_comparison.parquet"),
            index=False,
        )

        orders['transport_type'] = 'manual'
        use_hub_route = orders["loaded"] & (orders["l4_cost_eur"] < orders["l0_cost_eur"])
        orders.loc[use_hub_route, "transport_type"] = "hub"

        # apply the share_hub_based param
        rng = np.random.default_rng(SEED)
        p_hub = self.scenario_data.share_hub_based
        hub_orders_index = orders.index[orders['transport_type'] == 'hub']
        to_change = rng.choice(hub_orders_index, size=int(len(hub_orders_index) * (1- p_hub)), replace=False)
        orders.loc[to_change, 'transport_type'] = 'manual'
        loaded_order_count = int(orders["loaded"].sum())
        loaded_hub_orders = int((orders["loaded"] & orders["transport_type"].eq("hub")).sum())
        print(
            "Cost-based loaded-order assignment: "
            f"L4={loaded_hub_orders}, L0={loaded_order_count - loaded_hub_orders}."
        )

        # split in hub-based and manual
        mask = orders["transport_type"] == "hub"
        hub_based_orders = orders.loc[mask].copy()
        manual_orders = orders.loc[~mask].copy()

        # generate test orders here since all required information is available here
        if self.scenario_data.mode == TESTING_MODE and self.scenario_data.scenario_id != "s-t09":
            hub_based_orders = hub_based_orders.sort_values(by="timestamp", ascending=True)
            hub_based_orders = hub_based_orders[:2]

        # process non-hub orders
        sim_orders, postprocessing_orders = self._process_non_hub_orders(manual_orders, driving_modality="manual")
        sim_orders.to_parquet(Path(self.scenario_data.paths["input"], 'non_hub_orders.parquet'),
                                     engine='pyarrow')
        postprocessing_orders.to_parquet(Path(self.scenario_data.paths["input"],
                                              'postprocessing_orders.parquet'), engine='pyarrow')

        # prepare to store hub-based orders on disk
        hub_based_orders = hub_based_orders.drop(columns=["loaded", "hub_route_energy_loaded_kwh",
                                                         "hub_route_energy_unloaded_kwh"])
        hub_based_orders = gpd.GeoDataFrame(hub_based_orders, geometry="origin_coords", crs=GEODETIC_SYSTEM)
        hub_based_orders["destination_coords"] = gpd.GeoSeries(hub_based_orders["destination_coords"],
                                                               crs=hub_based_orders.crs)


        if self.scenario_data.scenario_id in QUEUE_TEST_SCENARIOS:
            hub_based_orders = hub_based_orders.loc[hub_based_orders.index.repeat(5)].reset_index(drop=True)

        # assign order IDs
        num_id_digits = len(str(len(hub_based_orders)))
        hub_based_orders = hub_based_orders.reset_index(drop=True)
        hub_based_orders["order_id"] = [
            f"hub_order_{i:0{num_id_digits}d}" for i in range(1, len(hub_based_orders) + 1)
        ]

        hub_based_orders.to_parquet(Path(self.scenario_data.paths["input"], 'hub_orders.parquet'),
                                    engine='pyarrow')

        return


    def _process_non_hub_orders(self, non_hub_orders, driving_modality: str):
        # merge the stops into the df
        non_hub_orders = non_hub_orders.merge(
            self.conventional_charging_stop_data,
            on=["route_id", "loading_region", "unloading_region"],
            how="left",
        )

        # match stops and travel time with the respective loading state
        non_hub_orders['stops'] = np.where(non_hub_orders['loaded'],
                                           non_hub_orders[f'stops_loaded_{driving_modality}'],
                                           non_hub_orders[f'stops_unloaded_{driving_modality}'])
        non_hub_orders['travel_time'] = np.where(non_hub_orders['loaded'],
                                                 non_hub_orders[f'travel_time_loaded_{driving_modality}'],
                                                 non_hub_orders[f'travel_time_unloaded_{driving_modality}'])

        # sort orders, separate non-simulation-relevant orders, process manual and hub-based orders
        relevant_break_types = {"charging required", "break required"}
        mask = non_hub_orders["stops"].isna()
        simulation_orders = non_hub_orders.loc[~mask].copy()
        postprocessing_orders = non_hub_orders.loc[mask].copy()
        stop_relevance = (
            simulation_orders["stops"]
            .explode()
            .map(lambda stop: stop.get("break_type") in relevant_break_types if isinstance(stop, dict) else False)
            .groupby(level=0)
            .any()
        )
        simulation_order_mask = stop_relevance.reindex(simulation_orders.index, fill_value=False).to_numpy()
        additional_postprocessing_orders = simulation_orders[~simulation_order_mask]

        simulation_orders = simulation_orders[simulation_order_mask]
        postprocessing_orders = pd.concat([postprocessing_orders, additional_postprocessing_orders], ignore_index=True)

        if self.scenario_data.mode == TESTING_MODE:
            if self.scenario_data.scenario_id == "s-t07" or self.scenario_data.scenario_id == "s-t08":
                simulation_orders = simulation_orders.sort_values(by="timestamp", ascending=True)
                simulation_orders = simulation_orders[:2]
                postprocessing_orders = postprocessing_orders.iloc[0:0]
            elif self.scenario_data.scenario_id != "s-t09":
                # no non-hub orders in other test cases
                simulation_orders = simulation_orders.iloc[0:0]
                postprocessing_orders = postprocessing_orders.iloc[0:0]
            else:
                pass  # s-t09 is full population test

        # prepare the postprocessing data for storage
        postprocessing_orders["public_charging_kwh"] = postprocessing_orders["stops"].map(
            _boundary_public_charging_energy
        ).astype(float)
        # keep only relevant columns
        postprocessing_orders = postprocessing_orders[['timestamp', 'loading_region', 'unloading_region', 'loaded',
                                                       'route_id', 'travel_time', 'public_charging_kwh']]
        # add route data
        postprocessing_orders = postprocessing_orders.merge(self.conventional_route_data, on='route_id', how='left')
        # select the suitable energy consumption
        postprocessing_orders['energy_consumption_kwh'] = np.where(
            postprocessing_orders['loaded'],
            postprocessing_orders['ec_total_loaded_kwh'],
            postprocessing_orders['ec_total_unloaded_kwh']
        )
        postprocessing_orders = postprocessing_orders.drop(columns=['ec_total_loaded_kwh', 'ec_total_unloaded_kwh'])
        # add IDs
        num_id_digits_pp = len(str(len(postprocessing_orders)))
        postprocessing_orders = postprocessing_orders.reset_index(drop=True)
        postprocessing_orders["order_id"] = [
            f"{driving_modality}_pp_order_{i:0{num_id_digits_pp}d}"
            for i in range(1, len(postprocessing_orders) + 1)
        ]


        # prepare the simulation-relevant manual orders
        # drop irrelevant cols
        simulation_orders = simulation_orders[['timestamp', 'loading_region', 'unloading_region', 'loaded',
                                               'transport_type', 'route_id', 'stops', 'travel_time']]
        simulation_orders = simulation_orders.merge(
            self.charging_option_data,
            on=["route_id", "loading_region", "unloading_region"],
            how="left",
        )
        pre_highway_stop_seconds = simulation_orders["stops"].map(
            lambda stops: sum(
                float(stop.get("stop_duration") or 0.0)
                for stop in stops
                if stop.get("break_type") == "before_highway"
            )
        )
        simulation_orders["sim_start_timestamp"] = (
            pd.to_datetime(simulation_orders["timestamp"])
            + pd.to_timedelta(
                simulation_orders["travel_time_first_leg"] + pre_highway_stop_seconds,
                unit="s",
            )
        )
        simulation_orders['sim_start_hub_id'] = simulation_orders["sim_start_osm_id"].map(self.node_hub_mapping)
        simulation_orders['sim_end_hub_id'] = simulation_orders["sim_end_osm_id"].map(self.node_hub_mapping)
        unmapped_start_nodes = (
            simulation_orders.loc[simulation_orders["sim_start_hub_id"].isna(), "sim_start_osm_id"]
            .drop_duplicates()
            .tolist()
        )
        unmapped_end_nodes = (
            simulation_orders.loc[simulation_orders["sim_end_hub_id"].isna(), "sim_end_osm_id"]
            .drop_duplicates()
            .tolist()
        )
        if unmapped_start_nodes or unmapped_end_nodes:
            raise ValueError(
                f"Scenario {self.scenario_id} contains conventional charging-route nodes that are not present "
                f"in hub network {self.scenario_data.network_id}. "
                f"Unmapped start nodes: {unmapped_start_nodes[:10]}; "
                f"unmapped end nodes: {unmapped_end_nodes[:10]}."
            )
        last_simulated_stops = simulation_orders["stops"].apply(
            lambda stops: next(
                stop
                for stop in reversed(stops)
                if stop.get("break_type") in relevant_break_types
            )
        )
        simulation_orders["len_last_leg"] = last_simulated_stops.map(
            lambda stop: stop["remaining_distance_to_destination"]
        )
        simulation_orders["travel_time_last_leg"] = last_simulated_stops.map(
            lambda stop: stop["remaining_travel_time_to_destination"]
        )
        simulation_orders["ec_last_leg"] = last_simulated_stops.map(
            lambda stop: stop["remaining_consumption_to_destination"]
        )
        simulation_orders['ec_first_leg'] = np.where(simulation_orders['loaded'],
                                                     simulation_orders['ec_first_leg_loaded_kwh'],
                                                     simulation_orders['ec_first_leg_unloaded_kwh'])
        simulation_orders['ec_total'] = np.where(simulation_orders['loaded'],
                                                 simulation_orders['ec_total_loaded_kwh'],
                                                 simulation_orders['ec_total_unloaded_kwh'])
        simulation_orders = simulation_orders.drop(columns=['ec_first_leg_loaded_kwh', 'ec_first_leg_unloaded_kwh',
                                                            'ec_last_leg_loaded_kwh', 'ec_last_leg_unloaded_kwh',
                                                            'ec_total_loaded_kwh', 'ec_total_unloaded_kwh'])

        # add IDs
        num_id_digits = len(str(len(simulation_orders)))
        simulation_orders = simulation_orders.reset_index(drop=True)
        simulation_orders["order_id"] = [
            f"{driving_modality}_order_{i:0{num_id_digits}d}" for i in range(1, len(simulation_orders) + 1)
        ]

        return simulation_orders, postprocessing_orders
