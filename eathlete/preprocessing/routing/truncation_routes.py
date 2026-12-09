"""Clip international freight routes to the simulated road network."""

from eathlete.preprocessing.parser.parser_01_nuts_geodata import read_in_01_nuts_geodata
from eathlete.preprocessing.config import GRAPH_HOPPER_BATCH_SIZE, GRAPH_HOPPER_URL, GRAPH_HOPPER_PROFILE
from eathlete.preprocessing.routing.graph_hopper import GraphHopperRouter
from eathlete.utils.sql import push_df_to_db, query_df_from_db, run_sql_statement, db_transaction

import math
from contextlib import nullcontext
import warnings
import geopandas as gpd

warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in line_locate_point",
    category=RuntimeWarning,
)


class TruncationRoutesGenerator:
    """Determine where freight routes enter and leave the simulated area."""
    def __init__(self, location_code, nuts_version):
        self.location_code = location_code
        self.nuts_version = nuts_version
        nuts_data = read_in_01_nuts_geodata(self.nuts_version, return_type="gdf")
        self.nuts3_data = nuts_data[nuts_data["nuts_level"] == 3].reset_index(drop=True)
        self.location_polygon = nuts_data[nuts_data["nuts_code"] == location_code]["geometry"].values[0]
        self.location_subregions = self.nuts3_data[self.nuts3_data["country_code"] == location_code][["nuts_code", "geometry"]]

    def generate_truncation_table(self, *, force_regen: bool = False):
        """
        Store regional route crossings for the configured country and NUTS version.

        :param force_regen: Replace the stored scope when true. Otherwise fill missing pairs.
        """
        nuts3_regions = self.nuts3_data[["nuts_code", "centroid_coords"]]
        # generate the truncation table including all region-to-region connections
        truncation_table = (
            nuts3_regions.rename(columns={"nuts_code": "loading_region", "centroid_coords": "loading_centroid"})
            .merge(nuts3_regions.rename(columns={"nuts_code": "unloading_region", "centroid_coords": "unloading_centroid"}), how="cross")
            .query("loading_region != unloading_region").reset_index(drop=True)
        )
        # add additional information
        truncation_table["location_code"] = self.location_code
        truncation_table["nuts_version"] = self.nuts_version

        # only route pairs that are not already in the DB
        existing_routes = query_df_from_db(
            "query_truncation_table_keys",
            cache_result=False,
            params={"location_code": self.location_code, "nuts_version": self.nuts_version},
        )
        if force_regen:
            routes_to_generate = truncation_table
        else:
            existing_routes["_exists"] = True
            routes_to_generate = truncation_table.merge(
                existing_routes, on=["loading_region", "unloading_region"], how="left"
            )
            routes_to_generate = routes_to_generate[routes_to_generate["_exists"].isna()].drop(columns="_exists").reset_index(drop=True)

        total_routes = len(routes_to_generate)
        if total_routes == 0:
            print(f"All {len(truncation_table)} routes for {self.location_code} and NUTS {self.nuts_version} already exist.")
            return truncation_table

        num_batches = math.ceil(total_routes / GRAPH_HOPPER_BATCH_SIZE)
        print(f"{len(existing_routes)} routes already exist, "
              f"{'refreshing' if force_regen else 'routing missing'} "
              f"{total_routes} routes in {num_batches} batches...")

        # initialize router
        router = GraphHopperRouter(
            base_url=GRAPH_HOPPER_URL,
            profile=GRAPH_HOPPER_PROFILE,
            timeout=50,
            max_workers=40,
        )

        # A refresh replaces the complete scope atomically; resume commits each missing batch.
        with db_transaction() if force_regen else nullcontext(None) as connection:
            if force_regen:
                run_sql_statement("del_truncation_table",
                                  params={"location_code": self.location_code, "nuts_version": self.nuts_version},
                                  connection=connection)
            # Process in batches
            for batch_idx in range(num_batches):
                start_idx = batch_idx * GRAPH_HOPPER_BATCH_SIZE
                end_idx = min((batch_idx + 1) * GRAPH_HOPPER_BATCH_SIZE, total_routes)

                print(f"\n=== Batch {batch_idx + 1}/{num_batches} (routes {start_idx} to {end_idx - 1}) ===")

                # Get batch subset
                batch_gdf = routes_to_generate.iloc[start_idx:end_idx].copy().reset_index(drop=True)
                route_infos = router.route_batch(batch_gdf["loading_centroid"].to_list(),
                                                 batch_gdf["unloading_centroid"].to_list(),
                                                 truncation_geometry=self.location_polygon,
                                                 location_subregions=self.location_subregions)

                if len(route_infos) != len(batch_gdf):
                    raise RuntimeError(
                        f"Batch {batch_idx + 1}/{num_batches} returned {len(route_infos)} routing results "
                        f"for {len(batch_gdf)} route pairs."
                    )

                failed_routes = [
                    (loading_region, unloading_region, info["error"])
                    for (loading_region, unloading_region), info in zip(
                        batch_gdf[["loading_region", "unloading_region"]].itertuples(index=False), route_infos
                    )
                    if "error" in info
                ]
                if failed_routes:
                    sample = "\n".join(
                        f"{loading_region} -> {unloading_region}: {error}"
                        for loading_region, unloading_region, error in failed_routes[:5]
                    )
                    raise RuntimeError(
                        f"Batch {batch_idx + 1}/{num_batches} had {len(failed_routes)}/{len(route_infos)} "
                        f"failed route(s). First failures:\n{sample}"
                    )

                route_info_gdf = gpd.GeoDataFrame(route_infos).reset_index(drop=True)
                if not batch_gdf.index.equals(route_info_gdf.index):
                    raise RuntimeError(f"Batch {batch_idx + 1}/{num_batches} has misaligned routing result indices.")
                truncation_batch = batch_gdf.join(route_info_gdf)
                if truncation_batch["passes_region"].isna().any():
                    raise RuntimeError(
                        f"Batch {batch_idx + 1}/{num_batches} contains missing routing results after joining."
                    )
                # Endpoints already inside the country do not need region reassignment.
                for endpoint in ("loading", "unloading"):
                    region = f"{endpoint}_region"
                    local = (
                        truncation_batch["passes_region"]
                        & truncation_batch[region].str.startswith(self.location_code)
                    )
                    truncation_batch.loc[local, f"trunc_{region}"] = truncation_batch.loc[local, region]

                column_order = ["loading_region", "loading_centroid", "unloading_region", "unloading_centroid",
                    "passes_region", "trunc_loading_region", "entry_point", "dist_before_entry", "trunc_unloading_region",
                    "exit_point", "dist_after_exit", "location_code", "nuts_version"]
                push_df_to_db("push_truncation_table", truncation_batch[column_order], connection=connection)
                print(f"Pushed batch {batch_idx + 1}/{num_batches} to DB")

        return truncation_table


if __name__ == "__main__":
    trg = TruncationRoutesGenerator(location_code="DE", nuts_version=2024)
    trg.generate_truncation_table()
