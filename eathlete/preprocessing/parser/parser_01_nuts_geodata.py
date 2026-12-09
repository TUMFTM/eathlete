"""Load NUTS boundaries and select routable representative points."""

from eathlete.filepaths_config import RAW_DATA_DIR, CACHE
from eathlete.preprocessing.routing.graph_hopper import GraphHopperRouter
from eathlete.preprocessing.config import (
    FRANKFURT_ROUTING_REFERENCE,
    GEODETIC_SYSTEM,
    GRAPH_HOPPER_PROFILE,
    GRAPH_HOPPER_URL,
)

import geopandas as gpd
import pandas as pd
from pathlib import Path
from joblib import Memory
from shapely import Point

cache = Memory(location=Path(CACHE, "parsed_data"), verbose=1)


@cache.cache
def read_in_01_nuts_geodata(reference_year, scale="03", return_type="gdf"):
    """
    Load Eurostat GISCO NUTS regions and resolve routable representative points. Use version to look up the release without loading the data.

    :param reference_year: Simulation year used to select the NUTS release.
    :param scale: GISCO resolution code. Supported values are 60, 20, 10, 03, and 01, with smaller codes giving finer detail.
    :param return_type: Use gdf for a GeoDataFrame, df for a DataFrame, or version for the release identifier.
    :return: Region data in the requested format or the NUTS release identifier.
    """
    if reference_year >= 2024:
        nuts_version = "2024"
    elif 2021 <= reference_year < 2024:
        nuts_version = "2021"
    else:
        raise NotImplementedError(f"Year {reference_year} is not supported.")

    # Version lookup is used by CI to determine which geojson must be downloaded first.
    if return_type == "version":
        return int(nuts_version)

    nuts_geodata = gpd.read_file(Path(RAW_DATA_DIR, "01_NUTS_Geodata", f"NUTS_RG_{scale}M_{nuts_version}_4326.geojson"))

    # transform the data to the correct coordinate reference system (CRS) for lat/lon
    nuts_geodata = nuts_geodata.to_crs(GEODETIC_SYSTEM)

    # drop irrelevant columns and rename for consistency
    nuts_geodata = nuts_geodata.drop(columns=["NUTS_NAME",
                                              "MOUNT_TYPE", "URBN_TYPE", "COAST_TYPE"])
    nuts_geodata = nuts_geodata.rename(columns={"NUTS_ID": "nuts_code",
                                                "CNTR_CODE": "country_code",
                                                "LEVL_CODE": "nuts_level",
                                                "NAME_LATN": "region_name"})

    for region in nuts_geodata.index:
        geometry = nuts_geodata.loc[region, 'geometry']
        nuts_geodata.at[region, 'centroid_coords'] = geometry.representative_point()
        nuts_geodata.at[region, "geometry"] = geometry

    # ensure that assigned geometries and centroid coordinates are routable
    router = GraphHopperRouter(base_url=GRAPH_HOPPER_URL, profile=GRAPH_HOPPER_PROFILE, timeout=50, max_workers=10)
    # manually replace overseas/island coords since they are not routable
    region_mappings = {
        # Canary Islands, Ceuta -> Cádiz
        "ES612": ["ES7", "ES70", "ES703", "ES704", "ES705", "ES706", "ES707", "ES708", "ES709", "ES63", "ES630"],
        "ES611": ["ES64", "ES640"],  # Melilla -> Almeria
        # French overseas regions -> Seine-Maritime (Le Havre)
        "FRD22": ["FRY", "FRY1", "FRY2", "FRY3", "FRY4", "FRY5", "FRY10", "FRY20", "FRY30", "FRY40", "FRY50"],
        # Norwegian islands -> Nordland
        "NO071": ["NO", "NO0", "NO0B", "NO0B1", "NO0B2"],
        # Azores, Madeira -> mainland Portugal (Lisbon)
        "PT1A0": ["PT2", "PT20", "PT200", "PT3", "PT30", "PT300"],
        # Landsbyggð's own representative point is not routable -> Reykjavik capital region
        "IS001": ["IS", "IS0", "IS002"],
        # Corse-du-Sud's own representative point is not routable -> Haute-Corse
        "FRM01": ["FRM02"],
        # Kefalonia's own representative point is not routable -> Corfu (Ionian Islands)
        "EL622": ["EL623"],
    }

    columns_to_copy = ["centroid_coords", "geometry"]

    for mapped_region, source_regions in region_mappings.items():
        replacement = nuts_geodata.loc[nuts_geodata["nuts_code"].eq(mapped_region), columns_to_copy].iloc[0]
        nuts_geodata.loc[
            nuts_geodata["nuts_code"].isin(source_regions), columns_to_copy] = replacement.to_numpy()

    # A point merely snapping to a truck-accessible edge may still belong to a disconnected
    # component. Routing every region to the same reference verifies main-network connectivity.
    reference_point = Point(*FRANKFURT_ROUTING_REFERENCE)
    centroid_points = nuts_geodata["centroid_coords"].to_list()
    reference_points = [reference_point] * len(centroid_points)
    route_results = router.route_batch(centroid_points, reference_points)
    non_accessible_indices = [
        index
        for index, route_result in zip(nuts_geodata.index, route_results)
        if not route_result or "error" in route_result
    ]

    # Find a nearby point inside each affected region that is connected to Frankfurt.
    for index in non_accessible_indices:
        row = nuts_geodata.loc[index]
        nuts_geodata.at[index, "centroid_coords"] = (
            router.find_point_connected_to_reference(
                row["centroid_coords"],
                row["geometry"],
                row["nuts_code"],
                reference_point,
            )
        )

    if return_type == "df":
        return pd.DataFrame(nuts_geodata)
    elif return_type == "gdf":
        return gpd.GeoDataFrame(nuts_geodata)
    else:
        raise NotImplementedError(f"Return type {return_type} is not supported.")


if __name__ == "__main__":
    ref_year = 2024
    nuts_data = read_in_01_nuts_geodata(ref_year, return_type="gdf")
    test = 0
