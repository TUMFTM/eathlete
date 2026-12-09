from eathlete.filepaths_config import HIGHWAY_DATA_DIR, CACHE
from eathlete.preprocessing.config import GEODETIC_SYSTEM, FACTOR_NETWORK_DISTANCE, SEED
from eathlete.preprocessing.parser.parser_01_nuts_geodata import read_in_01_nuts_geodata
from eathlete.preprocessing.parser.parser_05_unloaded_journeys import read_in_05_unloaded_journeys
from eathlete.preprocessing.parser.parser_06_loaded_journeys import read_in_06_loaded_journeys
from eathlete.preprocessing.parser.parser_07_truck_toll_performance_index import read_in_07_truck_toll_performance_index
from eathlete.preprocessing.parser.parser_08_dt_cargo import read_in_departure_distribution
from eathlete.utils.access import get_osmnx_graph
from eathlete.utils.sql import query_df_from_db, push_df_to_db, run_sql_statement, db_transaction

import pandas as pd
import numpy as np
import geopandas as gpd
from pathlib import Path
from joblib import Memory

# initialize cache (store on disk)
cache = Memory(location=Path(CACHE, "traffic_flow_preprocessing"), verbose=1)


@cache.cache
def get_unloaded_journey_sampling(reference_year):
    loaded_journey_data = read_in_06_loaded_journeys(reference_year)
    unloaded_journey_data = read_in_05_unloaded_journeys(reference_year)
    journey_data = pd.merge(loaded_journey_data, unloaded_journey_data, on=['min_payload', 'min_distance'], how='outer')
    # payload must be >= 15000 kg to apply for transport with semitrailers,
    # traffic flow data aligns with (un)loaded journey data for a threshold at 15000 kg payload
    journey_data = journey_data[journey_data["min_payload"] >= 15000]
    # unloaded journeys are shorter than loaded journeys, group them such that no NaNs remain
    payload_categories = journey_data['min_payload'].unique()
    journey_data_imputed = pd.DataFrame()
    for payload_category in payload_categories:
        journeys = journey_data[journey_data['min_payload'] == payload_category]

        national_journeys_list = journeys['num_unloaded_journeys_national'].tolist()
        journeys.loc[:, 'num_unloaded_journeys_national'] = extrapolate_traffic_flow(national_journeys_list)

        total_journeys_list = journeys['num_unloaded_journeys_total'].tolist()
        journeys.loc[:, 'num_unloaded_journeys_total'] = extrapolate_traffic_flow(total_journeys_list)

        journey_data_imputed = pd.concat([journey_data_imputed, journeys], ignore_index=True)

    # in the traffic flow data, we have no information regarding the payload
    # thus, the journey data is only grouped by route length
    journey_data = journey_data_imputed.groupby('min_distance', as_index=False).sum().drop(columns=["min_payload"])

    # calculate percentages of all load types
    total_journeys_loaded = journey_data['num_loaded_journeys_total'].sum()
    total_journeys_unloaded = journey_data['num_unloaded_journeys_total'].sum()
    journey_data["num_loaded_journeys_international"] = (journey_data['num_loaded_journeys_total']
                                                         - journey_data['num_loaded_journeys_national'])
    journey_data["num_unloaded_journeys_international"] = (journey_data['num_unloaded_journeys_total']
                                                           - journey_data['num_unloaded_journeys_national'])
    journey_data["unloaded_sampling_factor_national"] = (journey_data['num_unloaded_journeys_national']
                                                         / journey_data['num_loaded_journeys_national'])
    journey_data["unloaded_sampling_factor_international"] = (journey_data['num_unloaded_journeys_international']
                                                              / journey_data['num_loaded_journeys_international'])
    sampling_df = journey_data[
        ["min_distance", "unloaded_sampling_factor_national", "unloaded_sampling_factor_international"]]

    national_mapping = sampling_df.set_index('min_distance')['unloaded_sampling_factor_national'].to_dict()
    international_mapping = sampling_df.set_index('min_distance')['unloaded_sampling_factor_international'].to_dict()

    return national_mapping, international_mapping, total_journeys_loaded


def extrapolate_traffic_flow(flow_vals: list):
    """
    Redistribute pooled freight demand without changing its total.

    :param flow_vals: Counts by ordered distance band. NaNs mark missing bins and the last observed bin holds the pooled count.
    :return: List of counts in input order with the pooled count redistributed across its bin and the missing bins.
    """
    flow_vals = np.array(flow_vals, dtype=float)

    nan_idx = np.isnan(flow_vals)
    if not nan_idx.any():
        return flow_vals.tolist()

    # The last observed bin pools its count with the missing bins.
    observed_idx = ~nan_idx
    last_observed_idx = np.where(observed_idx)[0][-1]
    flow_to_distribute = flow_vals[last_observed_idx]

    # exclude last observed value from fitting
    fit_idx = observed_idx.copy()
    fit_idx[last_observed_idx] = False
    x_fit = np.where(fit_idx)[0]
    y_fit = flow_vals[x_fit]

    # log-linear fit
    m, b = np.polyfit(x_fit, np.log(y_fit), 1)

    # Redistribute the pooled total over its original bin and the missing bins.
    redistribution_idx = nan_idx.copy()
    redistribution_idx[last_observed_idx] = True
    x_redistribute = np.where(redistribution_idx)[0]
    predicted = np.exp(m * x_redistribute + b)

    # scale to match total flow
    predicted_scaled = predicted * (flow_to_distribute / predicted.sum())

    # Assign the integer remainder to the first bin to preserve the total.
    predicted_int = np.floor(predicted_scaled).astype(int)
    predicted_int[0] += int(flow_to_distribute - predicted_int.sum())

    # Replace the pooled bin as well as filling the missing bins.
    flow_vals[redistribution_idx] = predicted_int

    return flow_vals.tolist()


@cache.cache
def generate_departure_distribution(reference_year: int):
    """
    Combine daily truck toll activity with the hourly DT Cargo departure profile.

    :param reference_year: Year for which to construct the departure distribution.
    :return: DataFrame with departure sampling weights for each hour of the year.
    """
    departure_distribution = read_in_07_truck_toll_performance_index(reference_year=reference_year)
    total = departure_distribution["non-adjusted"].sum()
    departure_distribution["share"] = departure_distribution["non-adjusted"] / total
    departure_distribution = departure_distribution.drop(columns=["non-adjusted", "adjusted"])

    hourly_departure_distribution = read_in_departure_distribution()
    departure_distribution["hourly_data"] = departure_distribution["weekday"].map(hourly_departure_distribution)

    rows = []

    for _, row in departure_distribution.iterrows():
        probs = [v for k, v in sorted(row["hourly_data"].items())]
        hours = [k for k, _ in sorted(row["hourly_data"].items())]

        for hour, prob in zip(hours, probs):
            rows.append({
                "date": row["date"] + pd.to_timedelta(hour - 1, unit='h'),
                "weekday": row["weekday"],
                "order_share": prob * row["share"]
            })

    departure_distribution = pd.DataFrame(rows)

    return departure_distribution


class NUTSTrafficFlowPreprocessor:
    """
    The NUTSTrafficFlowPreprocessor has three core functions that must be executed subsequently:
    1) Distribute the traffic flow down to the NUTS3 level. This is required since in the original data,
       regions with low traffic volumes are aggregated
    2) Truncate the traffic flow: If only a specific region is of interest, e.g., Germany, the traffic flows
       can be truncated, such only the German part of the route is retained. Then, first and last NUTS3 region in the
       specified region are identified and stored
    3) Consolidate the traffic flow: Through truncation, flows with the same origin and destination region exist.
       This function consolidates these flows while storing the information on original start and destination.
    4) Schedule the traffic flow: Create orders out of the traffic flow, add timestamp to each order
    """
    def __init__(self, location_code: str, reference_year: int, use_cached_data=False):
        # basic data
        self.location_code = location_code
        self.reference_year = reference_year
        self.use_cached_data = use_cached_data
        self.motorway_network = get_osmnx_graph(Path(HIGHWAY_DATA_DIR, location_code, "motorway_network.graphml"))
        sql_import = query_df_from_db("query_traffic_flow", cache_result=self.use_cached_data,
                                      params={"reference_year": reference_year,
                                              "location_code": location_code})
        assert len(sql_import) > 0, f"Please make sure that traffic flow data for {reference_year} is available in the database"
        self.traffic_flow = sql_import.drop(columns=["year", "base_region"])

        # processing/processed data
        self.nuts_regions = read_in_01_nuts_geodata(reference_year=reference_year)
        self.nuts_version = read_in_01_nuts_geodata(reference_year=reference_year, return_type="version")
        self.nuts_hierarchy = self._get_nuts_hierarchy()

        self.distributed_traffic_flow = None
        self.truncated_traffic_flow = None
        self.consolidated_traffic_flow = None
        self.scheduled_traffic_flow = None

    def _get_nuts_hierarchy(self):
        """
        extracts the hierarchy of nuts regions from the given table
        :return: dict
        """
        nuts_regions = self.nuts_regions.copy()
        nuts_regions = nuts_regions.drop(columns=["region_name"])
        nuts_regions = nuts_regions.rename(columns={"nuts_code": "child_region"})

        nuts_hierarchy = {0: None, 1: None, 2: None, 3: None}  # numbers indicate the NUTS levels

        for nuts_level in nuts_hierarchy.keys():
            if nuts_level < 3:
                regions = nuts_regions[nuts_regions["nuts_level"] == nuts_level + 1].copy()
                regions.loc[:, "parent_region"] = regions["child_region"].str[:-1]
                nuts_hierarchy[nuts_level] = regions.groupby("parent_region")["child_region"].apply(list).reset_index()
                nuts_hierarchy[nuts_level] = nuts_hierarchy[nuts_level].set_index("parent_region")[
                    "child_region"].to_dict()

            # level 3 has no child regions and has to be handled separately
            else:
                regions = nuts_regions[nuts_regions["nuts_level"] == nuts_level].copy()
                regions["duplicate_column"] = regions["child_region"]
                nuts_hierarchy[nuts_level] = regions.set_index("child_region")["duplicate_column"].to_dict()

        return nuts_hierarchy

    def _get_nuts_id_by_str(self, location_name: str):
        """
        Resolve a region name to a unique NUTS3 code.

        :param location_name: Case-insensitive pattern to match against region names.
        :return: Matching NUTS3 code.
        :raises AssertionError: If the pattern matches zero or multiple regions.
        """
        nuts_ids = self.nuts_regions[self.nuts_regions["nuts_level"] == 3]
        nuts_ids = nuts_ids[nuts_ids["region_name"].str.contains(location_name, case=False, na=False)]

        # throw an error if not one and only one element is returned
        assert len(nuts_ids) == 1, "Please use an unambiguous String to identify exactly one region"

        nuts_id = nuts_ids["nuts_code"].iat[0]

        return nuts_id

    # define functions for modular tasks related to the distribution of traffic flows
    @staticmethod
    def prepare_level_traffic_flow(level, traffic_flow):
        """Filter, rename, and prepare traffic flow DataFrame for a given NUTS level."""
        df = traffic_flow[traffic_flow["nuts_level"] == level].drop(columns=["nuts_level"]).copy()
        return df

    @staticmethod
    def apply_mapping(df, columns, nuts_mapping):
        """Apply nuts_mapping to specified columns and explode lists. This method substitutes all NUTS codes
        with a list of their child regions. Subsequently, existing connections from the next level can be removed."""
        for col in columns:
            df[col] = df[col].apply(lambda x: nuts_mapping.get(x, x))
        df = df.explode(columns[0]).explode(columns[1])
        return df

    @staticmethod
    def filter_by_next_level(df, next_level_df, cols_to_compare):
        """Remove rows from df that exist in the next level DataFrame."""
        merged = df.merge(next_level_df[cols_to_compare], on=cols_to_compare, how='left', indicator=True)
        return merged[merged['_merge'] == 'left_only'].drop(columns=['_merge'])

    @staticmethod
    def _replace_nuts_id(traffic_flow, nuts_id_to_replace, new_nuts_id):
        traffic_flow["loading_region"] = traffic_flow["loading_region"].apply(
            lambda x: new_nuts_id if isinstance(x, str) and nuts_id_to_replace in x else x)
        traffic_flow["unloading_region"] = traffic_flow["unloading_region"].apply(
            lambda x: new_nuts_id if isinstance(x, str) and nuts_id_to_replace in x else x)

        # the newly replaced data must be added to the existing transport flow
        traffic_flow = traffic_flow.groupby(["loading_region", "unloading_region", "nuts_level"],
                                            as_index=False)["num_tours"].sum()

        return traffic_flow

    def _prepare_traffic_flow(self) -> pd.DataFrame:
        """
        Normalize traffic flow data to align with official NUTS regions.
        """
        tf = self.traffic_flow.copy()

        replacements = {
            # 1) map the UK's traffic flow to Calais (UK is included in traffic flow data but not in NUTS regions)
            "UK": self._get_nuts_id_by_str("Calais"),
            # 2) map Bosnia to Croatia since Bosnia is not included in the official NUTS regions
            "BA": "HR",
            # 3) map Belarus to Poland since Belarus is not included in the official NUTS regions
            "BY": "PL",
            # 4) map Russia to Poland since Russia is not included in the official NUTS regions
            "RU": "PL",
        }

        for src, dst in replacements.items():
            tf = self._replace_nuts_id(tf, src, dst)

        return tf

    def _distribute_and_expand_to_nuts3(self, traffic_flow: pd.DataFrame) -> pd.DataFrame:
        """
        Distribute traffic flow hierarchically from coarse NUTS levels to NUTS3,
        then expand to a complete NUTS3 × NUTS3 matrix.
        """
        nuts_mapping = {k: v for sub in self.nuts_hierarchy.values() for k, v in sub.items()}

        traffic_flow = traffic_flow.assign(_source_flow_id=np.arange(len(traffic_flow)))
        cols = ["loading_region", "unloading_region"]
        level_dfs = [self.prepare_level_traffic_flow(level, traffic_flow) for level in range(4)]

        # Hierarchical redistribution
        for i in range(len(level_dfs) - 1):
            df = self.apply_mapping(level_dfs[i], cols, nuts_mapping)

            counts = df.groupby(df.index).size()
            df["num_tours"] = df["num_tours"] / df.index.map(counts)

            df = self.filter_by_next_level(df, level_dfs[i + 1], cols)
            level_dfs[i + 1] = pd.concat([df, level_dfs[i + 1]], ignore_index=True)

        df = level_dfs[-1]
        # Round each source flow without losing or creating journeys across its allocations.
        for _, group in df.groupby("_source_flow_id", sort=False):
            values = group["num_tours"].to_numpy()
            rounded = np.floor(values).astype(int)
            remainder = int(round(values.sum())) - rounded.sum()
            order = np.argsort(-(values - rounded), kind="stable")
            rounded[order[:remainder]] += 1
            df.loc[group.index, "num_tours"] = rounded
        df["num_tours"] = df["num_tours"].astype(int)

        # Merge duplicates caused by remapping (e.g. UK → Calais)
        df = df.groupby(["loading_region", "unloading_region"], as_index=False)["num_tours"].sum()

        # Build full NUTS3 × NUTS3 matrix
        nuts3 = self.nuts_regions.query("nuts_level == 3")["nuts_code"].to_numpy()

        matrix = pd.MultiIndex.from_product([nuts3, nuts3], names=["loading_region", "unloading_region"])

        # drop connections with loading region = unloading region
        result = pd.DataFrame(index=matrix).reset_index().query("loading_region != unloading_region")
        result = result.reset_index(drop=True)
        result["num_tours"] = 0

        result = result.merge(df, how="left", on=["loading_region", "unloading_region"], suffixes=("", "_new"))

        result["num_tours"] = result["num_tours_new"].fillna(0).astype(int)
        return result.drop(columns="num_tours_new")

    def _add_distances(self, df: pd.DataFrame) -> pd.Series:
        """
        Attach centroid points and compute network-adjusted distances.
        """
        region_to_point = self.nuts_regions.set_index("nuts_code")["centroid_coords"].to_dict()
        df["loading_point"] = df["loading_region"].map(region_to_point)
        df["unloading_point"] = df["unloading_region"].map(region_to_point)

        gdf = gpd.GeoDataFrame(df, geometry="loading_point", crs=GEODETIC_SYSTEM)
        unloading = gpd.GeoSeries(df["unloading_point"], crs=GEODETIC_SYSTEM)

        # Calculate geodesic distance before applying the road-network distance factor.
        _, _, distance_m = gdf.crs.get_geod().inv(
            gdf.geometry.x.to_numpy(),
            gdf.geometry.y.to_numpy(),
            unloading.x.to_numpy(),
            unloading.y.to_numpy(),
        )
        df["distance_km"] = distance_m * FACTOR_NETWORK_DISTANCE / 1000

        return df["distance_km"]

    def _sample_unloaded_tours(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Sample unloaded tours based on distance bins and tour type, then finalize
        output structure and metadata.
        """
        nat_map, int_map, total_loaded = (
            get_unloaded_journey_sampling(reference_year=self.reference_year) if self.use_cached_data
            else get_unloaded_journey_sampling.call(reference_year=self.reference_year)[0]
        )

        # check consistency
        num_tours = df["num_tours"].sum()
        num_tours_deviation = abs(total_loaded - num_tours)
        percentage_deviation = abs(1 - (total_loaded / num_tours)) * 100
        print(f"Traffic flow data and (un)loaded tour data deviate by {percentage_deviation}% "
              f"({num_tours_deviation} tours)")

        # classify in national and internation to assign the correct unloaded tour probability
        df["tour_type"] = np.where(
            df.loading_region.str.startswith(self.location_code)
            & df.unloading_region.str.startswith(self.location_code),
            "national",
            "international",
        )
        # distance bin to assign correct probabilities
        df["distance_bin"] = (df.distance_km // 50 * 50).clip(upper=1000)
        # assign sampling factor
        df["sampling_factor"] = np.where(
            df.tour_type.eq("national"), df.distance_bin.map(nat_map), df.distance_bin.map(int_map),
        )
        # sample unloaded tours, use Poisson distribution with expected mean val lambda = num_tours*sampling_factor
        rng = np.random.default_rng(SEED)
        df["unloaded_tours_sampled"] = rng.poisson(lam=df.num_tours * df.sampling_factor)

        # add unloaded tours for opposite direction
        flipped_flows = df[['loading_region', 'unloading_region', 'unloaded_tours_sampled']]
        flipped_flows = flipped_flows.rename(columns={'loading_region': 'unloading_region',
                                                      'unloading_region': 'loading_region'})
        df = df.merge(flipped_flows, on=['loading_region', 'unloading_region'], how='left', suffixes=("", "_flipped"))

        # return only relevant columns
        df["num_tours_loaded"] = df["num_tours"]
        df["num_tours_unloaded"] = df["unloaded_tours_sampled_flipped"]
        df["num_tours_total"] = (df.num_tours_loaded + df.num_tours_unloaded)
        df = df[["loading_region", "unloading_region", "num_tours_total", "num_tours_loaded", "num_tours_unloaded",
                 "loading_point", "unloading_point", "distance_km"]]

        df["base_region"] = self.location_code
        df["year"] = self.reference_year

        return df

    def distribute_traffic_flow(self) -> pd.DataFrame:
        """
        Allocate pooled freight demand to NUTS3, add distances, sample unloaded trips, and save the result.

        :return: DataFrame of distributed NUTS3 freight demand.
        """
        traffic_flow = self._prepare_traffic_flow()

        distributed = self._distribute_and_expand_to_nuts3(traffic_flow)
        distributed["distance_km"] = self._add_distances(distributed)
        distributed = self._sample_unloaded_tours(distributed)

        with db_transaction() as connection:
            run_sql_statement(
                "del_distributed_traffic_flow",
                params={"reference_year": self.reference_year, "location_code": self.location_code}, connection=connection,
            )
            push_df_to_db("push_distributed_traffic_flow", distributed, connection=connection)
        self.distributed_traffic_flow = distributed

        return distributed

    def truncate_traffic_flow(self):
        """
        Truncate the routes to the specified geography (the given OSM graph, e.g., Germany), i.e. if a route
        starts and ends outside Germany, only the first and last German NUTS region are stored.

        :return: traffic_flow_with_routes: pd.DataFrame
        """
        # read in processed distributed traffic flow data if available
        if self.distributed_traffic_flow is None:
            self.distributed_traffic_flow = query_df_from_db("query_distributed_traffic_flow",
                                                             geom_cols=["loading_point", "unloading_point"],
                                                             cache_result=self.use_cached_data,
                                                             params={"reference_year": self.reference_year,
                                                                     "base_region": self.location_code})
            if len(self.distributed_traffic_flow) == 0:
                self.distributed_traffic_flow = self.distribute_traffic_flow()

        traffic_flow = self.distributed_traffic_flow.copy()

        # read in truncation data (based on routes)
        truncation_table = query_df_from_db("query_truncation_table",
                                            geom_cols=["entry_point", "exit_point"],
                                            cache_result=self.use_cached_data,
                                            params={"nuts_version": self.nuts_version,
                                                    "location_code": self.location_code})

        # track the traffic flow before truncation filtering
        traffic_flow_before_trunc = traffic_flow[f"num_tours_total"].sum()
        truncated_traffic_flow = traffic_flow.merge(truncation_table,
                                                    on=["loading_region", "unloading_region"],
                                                    how="left")

        # drop all traffic flow that is not routed through the specified region
        truncated_traffic_flow["passes_region"] = truncated_traffic_flow["passes_region"].eq(True)
        truncated_traffic_flow = truncated_traffic_flow[truncated_traffic_flow["passes_region"]]
        # drop all connections without traffic flow
        truncated_traffic_flow = truncated_traffic_flow[truncated_traffic_flow["num_tours_total"] > 0]

        traffic_flow_after_trunc = truncated_traffic_flow[f"num_tours_total"].sum()
        num_tours_removed = traffic_flow_before_trunc - traffic_flow_after_trunc
        print(f"Removed {num_tours_removed} out of {traffic_flow_before_trunc} tours "
              f"({num_tours_removed/traffic_flow_before_trunc*100:.2f}%) by considering only tours that are routed "
              f"through {self.location_code}.")

        # calc start and end region
        truncated_traffic_flow["trunc_loading_region"] = (
            np.where(truncated_traffic_flow["trunc_loading_region"] == "NaN",
                     truncated_traffic_flow["loading_region"], truncated_traffic_flow["trunc_loading_region"]))
        truncated_traffic_flow["trunc_unloading_region"] = (
            np.where(truncated_traffic_flow["trunc_unloading_region"] == "NaN",
                     truncated_traffic_flow["unloading_region"], truncated_traffic_flow["trunc_unloading_region"]))

        # reset index to avoid problems with db upload, unify NaN vals
        truncated_traffic_flow = truncated_traffic_flow.reset_index(drop=True)

        # order columns for db push
        truncated_traffic_flow = truncated_traffic_flow[["loading_region", "unloading_region", "num_tours_total",
                                                         "num_tours_loaded", "num_tours_unloaded",
                                                         "trunc_loading_region", "entry_point", "dist_before_entry",
                                                         "trunc_unloading_region", "exit_point", "dist_after_exit",
                                                         "location_code", "year"]]

        with db_transaction() as connection:
            run_sql_statement(
                "del_truncated_traffic_flow",
                params={"reference_year": self.reference_year, "location_code": self.location_code}, connection=connection,
            )
            push_df_to_db("push_truncated_traffic_flow", truncated_traffic_flow, connection=connection)

        # drop columns that are not relevant here, df contains columns relevant for other purposes
        truncated_traffic_flow = truncated_traffic_flow.drop(columns=["entry_point", "exit_point",
                                                                      "dist_before_entry", "dist_after_exit"])

        self.truncated_traffic_flow = truncated_traffic_flow

        return truncated_traffic_flow

    def consolidate_traffic_flow(self):
        # group by 'trunc_loading_region' and 'trunc_unloading_region' and sum 'num_tours'
        # keep original values of 'loading_region', 'unloading_region', and 'num_tours' as lists for each group.
        # distribute traffic flow if not executed before
        # read in processed truncated traffic flow data if available
        """Consolidate source demand into origin–destination flows."""
        if self.truncated_traffic_flow is None:
            self.truncated_traffic_flow = query_df_from_db("query_truncated_traffic_flow",
                                                           cache_result=self.use_cached_data,
                                                           params={"reference_year": self.reference_year,
                                                                   "location_code": self.location_code})
            if len(self.truncated_traffic_flow) == 0:
                self.truncated_traffic_flow = self.truncate_traffic_flow()

        traffic_flow = self.truncated_traffic_flow.copy()

        # filter out rows where truncation did not work correctly
        num_tours_before_filtering = traffic_flow[f"num_tours_total"].sum()
        mask_valid = (traffic_flow["trunc_loading_region"].str.startswith(self.location_code)
                      & traffic_flow["trunc_unloading_region"].str.startswith(self.location_code))
        invalid_tours = traffic_flow[~mask_valid].copy()  # faulty rows where start or end are not in Germany
        traffic_flow = traffic_flow[mask_valid]  # rows where col1 or col2 starts with 'DE'
        removed_tours = invalid_tours[f"num_tours_total"].sum()
        print(f"Removed {removed_tours} out of {num_tours_before_filtering} tours"
              f" ({removed_tours / num_tours_before_filtering * 100:.2f}%) by considering only tours that "
              f"were routed correctly")

        # drop connections where trunc loading_region = trunc unloading_region
        num_tours_before_filtering = traffic_flow["num_tours_total"].sum()
        traffic_flow = traffic_flow[traffic_flow["trunc_loading_region"] != traffic_flow["trunc_unloading_region"]]
        num_tours_after_filtering = traffic_flow[f"num_tours_total"].sum()
        removed_tours = num_tours_before_filtering - num_tours_after_filtering
        print(f"Removed {removed_tours} out of {num_tours_before_filtering} tours "
              f"({removed_tours/num_tours_before_filtering*100:.2f}%) by considering only tours that go through "
              f"at least two NUTS regions.")

        # document the truncations, add columns with respective information
        local_start = traffic_flow["loading_region"].str.startswith(self.location_code)
        local_end = traffic_flow["unloading_region"].str.startswith(self.location_code)

        traffic_flow["num_tours_trunc_both"] = (~local_start & ~local_end) * traffic_flow["num_tours_total"]
        traffic_flow["num_tours_trunc_start"] = (~local_start & local_end) * traffic_flow["num_tours_total"]
        traffic_flow["num_tours_trunc_end"] = (local_start & ~local_end) * traffic_flow["num_tours_total"]

        consolidated_traffic_flow = (
            traffic_flow.groupby(['trunc_loading_region', 'trunc_unloading_region']).agg(
                num_tours_total=(f"num_tours_total", 'sum'),
                num_tours_loaded=(f"num_tours_loaded", 'sum'),
                num_tours_unloaded=(f"num_tours_unloaded", 'sum'),
                num_tours_trunc_both=("num_tours_trunc_both", 'sum'),
                num_tours_trunc_start=("num_tours_trunc_start", 'sum'),
                num_tours_trunc_end=("num_tours_trunc_end", 'sum'),
                original_start=('loading_region', lambda x: list(x)),
                original_destination=('unloading_region', lambda x: list(x)),
                original_num_tours_loaded=(f"num_tours_loaded", lambda x: list(x)),
                original_num_tours_unloaded=(f"num_tours_unloaded", lambda x: list(x)),
            ).reset_index())

        # Create a dictionary where each key is (loading_region, unloading_region) and
        # the value is a dict with the remaining data
        consolidated_traffic_flow["consolidation_documentation"] = [
            [dict(original_start=o, original_end=d, tours_loaded=l, tours_unloaded=u) for o, d, l, u in
             zip(row.original_start, row.original_destination, row.original_num_tours_loaded,
                 row.original_num_tours_unloaded)] for row in consolidated_traffic_flow.itertuples(index=False)]

        # clean up
        consolidated_traffic_flow = consolidated_traffic_flow.rename(
            columns={'trunc_loading_region': 'loading_region', 'trunc_unloading_region': 'unloading_region'})
        consolidated_traffic_flow["year"] = self.reference_year
        consolidated_traffic_flow["location_code"] = self.location_code
        consolidated_traffic_flow = consolidated_traffic_flow.reset_index(drop=True)

        # ensure correct column order for db push
        consolidated_traffic_flow = consolidated_traffic_flow[["loading_region", "unloading_region", "num_tours_total",
                                                               "num_tours_loaded", "num_tours_unloaded",
                                                               "num_tours_trunc_both", "num_tours_trunc_start",
                                                               "num_tours_trunc_end", "consolidation_documentation",
                                                               "year", "location_code"]]

        with db_transaction() as connection:
            run_sql_statement(
                "del_consolidated_traffic_flow",
                params={"reference_year": self.reference_year, "location_code": self.location_code}, connection=connection,
            )
            push_df_to_db(
                "push_consolidated_traffic_flow",
                consolidated_traffic_flow,
                json_cols=["consolidation_documentation"], connection=connection,
            )

        self.consolidated_traffic_flow = consolidated_traffic_flow

        return consolidated_traffic_flow

    def schedule_traffic_flow(self):
        # assign timestamps to the single orders
        # scheduling is done here to avoid storing all orders for all scenarios
        """Assign departure times to freight demand."""
        if self.consolidated_traffic_flow is None:
            self.consolidated_traffic_flow = query_df_from_db("query_consolidated_traffic_flow",
                                                              cache_result=self.use_cached_data,
                                                              params={"reference_year": self.reference_year,
                                                                      "location_code": self.location_code})
            if len(self.consolidated_traffic_flow) == 0:
                self.consolidated_traffic_flow = self.consolidate_traffic_flow()

        traffic_flow = self.consolidated_traffic_flow.copy()

        # numpy generator with seed for reproducibility
        rng = np.random.default_rng(seed=SEED)
        # distribute the orders according to the truck toll performance index and DT Cargo
        total_tours = traffic_flow["num_tours_total"].sum()
        order_distribution = (
            generate_departure_distribution(reference_year=self.reference_year) if self.use_cached_data
            else generate_departure_distribution.call(reference_year=self.reference_year)[0]
        )
        order_distribution["num_orders"] = rng.multinomial(total_tours, order_distribution["order_share"])
        order_distribution = order_distribution.drop(columns=["order_share"])

        # generate timestamps
        timestamps_array = np.repeat(order_distribution["date"].values, order_distribution["num_orders"].values)
        random_minutes = rng.integers(0, 60, size=timestamps_array.shape[0])
        timestamps_array = timestamps_array + random_minutes.astype("timedelta64[m]")
        rng.shuffle(timestamps_array)

        # generate expanded df
        repeated_idx = np.repeat(traffic_flow.index.values, traffic_flow["num_tours_total"].values)
        scheduled_traffic_flow = (traffic_flow.loc[repeated_idx, ["loading_region", "unloading_region"]]
                                  .reset_index(drop=True))
        scheduled_traffic_flow["timestamp"] = timestamps_array
        # Preserve each order's date while removing the intraday departure profile.
        # relevant for automation scenarios where it is potentially possible to distribute over the day
        uniform_minutes = np.random.default_rng(SEED + 1).integers(0, 24 * 60, size=len(timestamps_array))
        scheduled_traffic_flow["timestamp_uniform"] = (
            timestamps_array.astype("datetime64[D]") + uniform_minutes.astype("timedelta64[m]")
        ).astype(timestamps_array.dtype)

        # allocate additional tour information
        num_tours = len(scheduled_traffic_flow)
        loaded = np.zeros(num_tours, dtype=bool)
        trunc_start = np.zeros(num_tours, dtype=bool)
        trunc_end = np.zeros(num_tours, dtype=bool)

        block_starts = np.cumsum(np.r_[0, traffic_flow["num_tours_total"].values[:-1]])
        for start, row in zip(block_starts, traffic_flow.itertuples(index=False)):
            # Preserve loading and truncation jointly within each original flow.
            i = start
            for flow in row.consolidation_documentation:
                count = flow["tours_loaded"] + flow["tours_unloaded"]
                loaded[i:i + flow["tours_loaded"]] = True
                trunc_start[i:i + count] = not flow["original_start"].startswith(self.location_code)
                trunc_end[i:i + count] = not flow["original_end"].startswith(self.location_code)
                i += count

            if i != start + row.num_tours_total:
                raise ValueError(
                    f"Inconsistent documented total for {row.loading_region} -> {row.unloading_region}"
                )

        scheduled_traffic_flow["loaded"] = loaded
        scheduled_traffic_flow["trunc_start"] = trunc_start
        scheduled_traffic_flow["trunc_end"] = trunc_end

        # assert that all orders were processed correctly
        assert len(scheduled_traffic_flow) == total_tours
        assert scheduled_traffic_flow["loaded"].sum() == traffic_flow["num_tours_loaded"].sum()
        assert (scheduled_traffic_flow["trunc_start"].sum() == traffic_flow["num_tours_trunc_start"].sum()
                + traffic_flow["num_tours_trunc_both"].sum())
        assert (scheduled_traffic_flow["trunc_end"].sum() == traffic_flow["num_tours_trunc_end"].sum()
                + traffic_flow["num_tours_trunc_both"].sum())

        scheduled_traffic_flow = scheduled_traffic_flow[["timestamp", "timestamp_uniform", "loading_region", "unloading_region", "loaded",
                                                         "trunc_start", "trunc_end"]]
        scheduled_traffic_flow["year"] = self.reference_year
        scheduled_traffic_flow["location_code"] = self.location_code

        print(f"Scheduled {num_tours} tours, pushing into database...")

        # delete existing data before pushing updated data to db
        with db_transaction() as connection:
            run_sql_statement("del_scheduled_traffic_flow",
                              params={"reference_year": self.reference_year, "location_code": self.location_code}, connection=connection)

            # push data chunked to avoid MemoryError
            chunk_size = 1000000
            for start in range(0, len(scheduled_traffic_flow), chunk_size):
                chunk = scheduled_traffic_flow.iloc[start:start + chunk_size]
                push_df_to_db("push_scheduled_traffic_flow", chunk, connection=connection)
                print(f"Pushed {start + chunk_size} out of {len(scheduled_traffic_flow)} orders to the database")

        index_exists = run_sql_statement("check_scheduled_orders_index", fetch_one=True)[0]
        if index_exists:
            print("Rebuilding scheduled-order indexes...")
            run_sql_statement("reindex_scheduled_orders")
        else:
            print("Creating missing scheduled-order indexes...")
            run_sql_statement("create_scheduled_orders_index")
        run_sql_statement("analyze_scheduled_orders")
        self.scheduled_traffic_flow = scheduled_traffic_flow

        return scheduled_traffic_flow


if __name__ == "__main__":
    location = "DE"
    preprocessor = NUTSTrafficFlowPreprocessor(location_code=location, reference_year=2023, use_cached_data=True)

    dist_traffic_flow = preprocessor.distribute_traffic_flow()
    trunc_traffic_flow = preprocessor.truncate_traffic_flow()
    consolidated_traffic_flow = preprocessor.consolidate_traffic_flow()
    scheduled_traffic_flow = preprocessor.schedule_traffic_flow()
