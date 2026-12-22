"""Coordinate preprocessing from shared graphs and demand to MATSim inputs."""

from pathlib import Path

from eathlete.fleet_simulation.rerun import (
    base_scenario_id,
    is_network_rerun,
    is_order_rerun,
    is_scenario_rerun,
    normalize_rerun,
)
from eathlete.utils.access import get_osmnx_graph, query_df_from_db
from eathlete.utils.schemas import NetworkData, ScenarioData
from eathlete.utils.sql import db_transaction

from .charging_network.highway_network import HighwayNetworkGenerator, check_elevation_api
from .charging_network.hub_network import HubNetworkGenerator
from .matsim.config_file_generation import generate_matsim_config_file
from .matsim.input_plan_generation import generate_input_plan_xml, generate_travel_times_csv
from .matsim.network_generation import generate_charger_xml, generate_network_xml
from .matsim.vehicles_generation import generate_dvrp_vehicles_xml, generate_evehicles_xml
from .order_data.order_generation import OrderGenerator
from .order_data.traffic_flow_preprocessing import NUTSTrafficFlowPreprocessor
from .parser.parser_01_nuts_geodata import read_in_01_nuts_geodata
from .routing.charging import ChargingStopGenerator, SwapGenerator
from .routing.conventional_routes import ConventionalRoutesGenerator
from .routing.truncation_routes import TruncationRoutesGenerator


def preprocess_general_data(scenario_data: ScenarioData,
                            rerun: str = None,
                            use_cached_data: bool = False,
                            refreshed_truncation_scopes: set | None = None) -> None:
    rerun = normalize_rerun(rerun)
    if not is_network_rerun(rerun):
        print(f"Skipping general preprocessing because rerun is not network-related: {rerun}")
        return

    preprocess_graph_data(scenario_data, rerun=rerun, use_cached_data=use_cached_data)
    ensure_traffic_flow_data(scenario_data, rerun=rerun, use_cached_data=use_cached_data,
                             refreshed_truncation_scopes=refreshed_truncation_scopes)


# Shared network and routes


def preprocess_graph_data(scenario_data: ScenarioData,
                          rerun: str = None,
                          use_cached_data: bool = False) -> None:
    """Generate only shared graph and route artifacts, without processing orders."""
    rerun = normalize_rerun(rerun)
    if not is_network_rerun(rerun):
        print(f"Skipping graph preprocessing because rerun is not network-related: {rerun}")
        return

    ensure_foundational_graph_data(scenario_data, rerun=rerun)
    ensure_network_artifacts(scenario_data.network_data, rerun=rerun, use_cached_data=use_cached_data)


def ensure_foundational_graph_data(scenario_data: ScenarioData, rerun: str = None) -> None:
    """Prepare the foundational road graph inputs when needed."""
    if normalize_rerun(rerun) != "all":
        return

    check_elevation_api()

    location_config = scenario_data.network_data.location_config
    for path_name in ("complete_highway_network", "highway_network", "motorway_network"):
        path = location_config.paths[path_name]
        if path.exists():
            path.unlink()
            print(f"Deleted preprocessing artifact for rerun: {path}")

    highway_network_generator = HighwayNetworkGenerator(location_config.location_code)
    highway_network_generator.preprocess()


def ensure_network_artifacts(
    network_data: NetworkData,
    rerun: str | None = None,
    use_cached_data: bool = False,
) -> None:
    """Make the hub graph and routing tables available for the selected network."""
    network_rerun = is_network_rerun(rerun)
    if network_rerun:
        hub_network_generator = HubNetworkGenerator(network_data=network_data)
        hub_network_generator.generate_hub_network_graph(use_cached_data=use_cached_data)
    else:
        try:
            get_osmnx_graph(network_data.paths['hub_network'])
            print(f"Network {network_data.network_id} already exists, using stored network data.")
        except FileNotFoundError:
            hub_network_generator = HubNetworkGenerator(network_data=network_data)
            hub_network_generator.generate_hub_network_graph(use_cached_data=use_cached_data)
            print(f"Successfully preprocessed and saved hub network {network_data.network_id}.")

    # P06 supplies regional-leg metrics and hub paths. Parsed NUTS data supplies coordinates.
    # Both P05 and P06 contain one directed route for every distinct NUTS3 pair.
    nuts_data = read_in_01_nuts_geodata(reference_year=network_data.nuts_version, return_type="df")
    relevant_nuts3 = nuts_data[
        nuts_data["nuts_level"].eq(3)
        & nuts_data["country_code"].eq(network_data.location_config.location_code)
    ]
    expected_route_count = len(relevant_nuts3) * (len(relevant_nuts3) - 1)

    route_scope_params = {
        "location_code": network_data.location_config.location_code,
        "nuts_version": network_data.nuts_version,
    }
    complete_route_count = int(
        query_df_from_db("check_complete_routes", cache_result=False, params=route_scope_params).iloc[0, 0]
    )
    if complete_route_count != expected_route_count or network_rerun:
        if complete_route_count != expected_route_count:
            print(
                f"P05 route scope is incomplete: found {complete_route_count}, "
                f"expected {expected_route_count}. Regenerating it."
            )
        routes_generator = ConventionalRoutesGenerator(network_id=network_data.network_id)
        routes_generator.generate_routes()

    hub_route_count = int(
        query_df_from_db(
            "check_hub_routes",
            cache_result=False,
            params={"network_id": network_data.network_id},
        ).iloc[0, 0]
    )
    if hub_route_count != expected_route_count or network_rerun:
        if hub_route_count != expected_route_count:
            print(
                f"P06 route scope is incomplete: found {hub_route_count}, "
                f"expected {expected_route_count}. Regenerating it."
            )
        routes_generator = ConventionalRoutesGenerator(network_id=network_data.network_id)
        routes_generator.calc_charging_options()


# Shared demand and truncation


def preprocess_shared_order_data(scenario_data: ScenarioData,
                                 rerun: str = None,
                                 use_cached_data: bool = False,
                                 refreshed_truncation_scopes: set | None = None,
                                 phase: str = "all") -> None:
    """
    Prepare shared demand once per location and reference year.

    :param scenario_data: Scenario supplying the location and reference year.
    :param rerun: Scope controlling which shared inputs are regenerated.
    :param use_cached_data: Whether to reuse cached data when the rerun scope allows it.
    :param refreshed_truncation_scopes: Optional set of country and NUTS scopes refreshed in this run.
    :param phase: Run all steps, stop at truncation, or continue after truncation.
    """
    rerun = normalize_rerun(rerun)
    ensure_traffic_flow_data(scenario_data, rerun=rerun, use_cached_data=use_cached_data,
                             refreshed_truncation_scopes=refreshed_truncation_scopes, phase=phase)


def ensure_traffic_flow_data(scenario_data: ScenarioData, rerun: str = None, use_cached_data: bool = False,
                             refreshed_truncation_scopes: set | None = None,
                             phase: str = "all") -> None:
    """Ensure that shared demand data is available for scenario scheduling."""
    rerun = normalize_rerun(rerun)
    network_data = scenario_data.network_data
    scheduled_orders_exist = query_df_from_db(
        "check_scheduled_orders",
        cache_result=False,
        params={
            "reference_year": scenario_data.reference_year,
            "location_code": network_data.location_config.location_code,
        },
    ).iloc[0, 0]
    if not scheduled_orders_exist or rerun == "all" or is_order_rerun(rerun):
        tfp = NUTSTrafficFlowPreprocessor(
            location_code=network_data.location_config.location_code,
            reference_year=scenario_data.reference_year,
            use_cached_data=use_cached_data and not (is_order_rerun(rerun) or is_network_rerun(rerun)),
        )
        scope = (network_data.location_config.location_code, tfp.nuts_version)
        refresh_truncation = (is_network_rerun(rerun) or is_order_rerun(rerun)) and (
            refreshed_truncation_scopes is None or scope not in refreshed_truncation_scopes
        )
        if phase != "after-truncation":
            ensure_truncation_table(
                location_code=network_data.location_config.location_code,
                nuts_version=tfp.nuts_version,
                num_nuts3_regions=int(tfp.nuts_regions["nuts_level"].eq(3).sum()),
                rerun=rerun if refresh_truncation else None,
            )
            if refresh_truncation and refreshed_truncation_scopes is not None:
                refreshed_truncation_scopes.add(scope)
        if phase == "until-truncation":
            return
        if rerun == "all" or is_order_rerun(rerun):
            tfp.distribute_traffic_flow()
            tfp.truncate_traffic_flow()
            tfp.consolidate_traffic_flow()
        tfp.schedule_traffic_flow()


def ensure_truncation_table(location_code: str, nuts_version: int, num_nuts3_regions: int,
                            rerun: str = None) -> None:
    """Resume missing truncation pairs, or refresh the scope during an orders rerun."""
    force_regen = is_order_rerun(rerun) or is_network_rerun(rerun)
    if num_nuts3_regions < 2:
        raise ValueError("At least two NUTS-3 regions are required to generate truncation routes.")

    params = {"nuts_version": nuts_version, "location_code": location_code}
    expected_routes = num_nuts3_regions * (num_nuts3_regions - 1)
    existing_routes = int(
        query_df_from_db("check_truncation_table", cache_result=False, params=params).iloc[0, 0]
    )

    if existing_routes == expected_routes and not force_regen:
        print(
            f"Complete truncation table for {location_code} and NUTS {nuts_version} already exists "
            f"({existing_routes} routes)."
        )
        return

    action = "Refreshing" if force_regen else "Completing"
    print(f"{action} truncation table for {location_code} and NUTS {nuts_version} "
          f"({existing_routes}/{expected_routes} existing routes).")
    TruncationRoutesGenerator(
        location_code=location_code,
        nuts_version=nuts_version,
    ).generate_truncation_table(force_regen=force_regen)

    generated_routes = int(
        query_df_from_db("check_truncation_table", cache_result=False, params=params).iloc[0, 0]
    )
    if generated_routes != expected_routes:
        raise RuntimeError(
            f"Truncation table generation for {location_code} and NUTS {nuts_version} is incomplete: "
            f"expected {expected_routes} routes, found {generated_routes}."
        )


# Scenario-specific orders


def preprocess_scenario(scenario_data: ScenarioData,
                        rerun: str = None,
                        use_cached_data: bool = False):
    """
    Prepare shared freight data and generate scenario-specific orders.

    :param scenario_data: Scenario settings, network, and artifact paths.
    :param rerun: Scope controlling which preprocessing stages are refreshed.
    :param use_cached_data: Whether preprocessing may reuse cached inputs.
    """
    preprocess_shared_order_data(scenario_data, rerun=rerun, use_cached_data=use_cached_data)
    preprocess_scenario_orders(scenario_data, rerun=rerun, use_cached_data=use_cached_data)


def preprocess_scenario_orders(scenario_data: ScenarioData,
                               rerun: str = None,
                               use_cached_data: bool = False):
    """
    Prepare scenario-specific database rows and order Parquet inputs.

    :param scenario_data: Scenario settings, network, and output paths.
    :param rerun: Scope controlling which scenario artifacts are refreshed.
    :param use_cached_data: Whether preprocessing may reuse cached inputs.
    """
    rerun = normalize_rerun(rerun)
    ensure_foundational_graph_data(scenario_data, rerun=rerun)
    ensure_network_artifacts(scenario_data.network_data, rerun=rerun, use_cached_data=use_cached_data)
    regenerate_scenario_db_data(scenario_data, rerun=rerun, use_cached_data=use_cached_data)
    regenerate_scenario_input_files(scenario_data, rerun=rerun)


def regenerate_scenario_db_data(scenario_data: ScenarioData, rerun: str = None, use_cached_data: bool = False) -> None:
    """Refresh hub scenario records in PostgreSQL when missing or requested."""
    if scenario_data.scenario_type != "hub":
        return

    scenario_id = base_scenario_id(scenario_data.scenario_id)
    force_regen = is_scenario_rerun(rerun) or is_order_rerun(rerun)
    with db_transaction() as connection:
        swap_hubs_exist = query_df_from_db(
            "check_swap_hubs",
            cache_result=False,
            params={"scenario_id": scenario_id},
        ).iloc[0, 0]
        if (not swap_hubs_exist) or force_regen:
            swap_generator = SwapGenerator(scenario_data=scenario_data, use_cached_data=use_cached_data)
            swap_generator.calc_swap_hubs(connection=connection)


def regenerate_scenario_input_files(scenario_data: ScenarioData, rerun: str = None) -> None:
    """
    Write order inputs when they are missing or regeneration is requested.

    :param scenario_data: Scenario settings and input paths.
    :param rerun: Scope controlling whether existing order inputs are regenerated.
    """
    hub_orders_exist = Path(scenario_data.paths["input"], "hub_orders.parquet").is_file()
    non_hub_orders_exist = Path(scenario_data.paths["input"], "non_hub_orders.parquet").is_file()
    postprocessing_orders_exist = Path(scenario_data.paths["input"], "postprocessing_orders.parquet").is_file()
    required_order_data_exists = hub_orders_exist and non_hub_orders_exist and postprocessing_orders_exist

    if (not required_order_data_exists) or is_scenario_rerun(rerun) or is_order_rerun(rerun):
        hub_network = get_osmnx_graph(scenario_data.network_data.paths["hub_network"])
        routes = query_df_from_db(
            "query_hub_based_routes",
            cache_result=False,
            params={"network_id": scenario_data.network_id},
        )
        charging_stops = ChargingStopGenerator(scenario_data, hub_network).calc_charging_stops(routes)
        order_generator = OrderGenerator(
            scenario_data, hub_network=hub_network, route_data=routes, charging_stops=charging_stops,
        )
        order_generator.generate_orders()


# MATSim input assembly


def prepare_matsim_input(scenario_data: ScenarioData):
    """
    Write the configuration, network, fleet, plans, and travel-time files consumed by MATSim.

    :param scenario_data: Scenario with prepared order files and configured input and output paths.
    """
    scenario_data.paths["input"].mkdir(parents=True, exist_ok=True)
    generate_network_xml(scenario_data)
    generate_charger_xml(scenario_data)
    generate_matsim_config_file(scenario_data)
    generate_evehicles_xml(scenario_data, include_completion_energy=True)
    generate_dvrp_vehicles_xml(scenario_data)
    generate_travel_times_csv(scenario_data)
    generate_input_plan_xml(scenario_data)
