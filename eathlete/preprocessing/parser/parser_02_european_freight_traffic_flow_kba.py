"""Parse KBA European freight demand and average payloads."""

from eathlete.filepaths_config import RAW_DATA_DIR, CACHE
from eathlete.utils.sql import push_df_to_db

import pandas as pd
from pathlib import Path
from joblib import Memory

cache = Memory(location=Path(CACHE, "traffic_flow_preprocessing"), verbose=1)


def remove_anonymized_flow(traffic_flow: pd.DataFrame, column_name: str, indicator: str) -> pd.DataFrame:
    """
    Exclude rows whose region codes contain the anonymization marker after the country prefix.

    :param traffic_flow: Source freight records.
    :param column_name: Region-code column to check.
    :param indicator: Pattern identifying an anonymized region.
    :return: Filtered freight records.
    """
    column_to_check = traffic_flow[column_name].copy().str.slice(start=2)
    mask = column_to_check.str.contains(indicator, na=False)
    traffic_flow = traffic_flow[~mask]  # ~ operator inverts the bool series

    return traffic_flow


def read_in_kba_df(reference_year):
    # use values from the specified reference year
    kba_df = pd.read_csv(Path(RAW_DATA_DIR, '02_European_Freight_Traffic_Flow_KBA',
                              f"ve7_2010_2024.csv"), delimiter=";")
    kba_df = kba_df.loc[kba_df['Jahr'] == reference_year]
    return kba_df


def read_in_02_european_freight_traffic_flow_kba(reference_year):
    traffic_flow = read_in_kba_df(reference_year=reference_year)
    # modify the column indicating the NUTS level
    traffic_flow = traffic_flow.assign(nuts_level=traffic_flow["Satzart"].str[-1])

    # keep only numeric rows (the remaining traffic flow with unknown regions is not allocatable)
    # in the new 2023 dataset, remaining traffic is indicated additionally by the letter "Z"
    traffic_flow = traffic_flow[traffic_flow["nuts_level"].str.isdigit()]
    traffic_flow = remove_anonymized_flow(traffic_flow, "Beladeregion", "X")
    traffic_flow = remove_anonymized_flow(traffic_flow, "Beladeregion", "Z")
    traffic_flow = remove_anonymized_flow(traffic_flow, "Entladeregion", "X")
    traffic_flow = remove_anonymized_flow(traffic_flow, "Entladeregion", "Z")
    # the country code can also be "XX"
    traffic_flow = traffic_flow[~traffic_flow['Beladeregion'].str.contains("XX", case=False, na=False)]
    traffic_flow = traffic_flow[~traffic_flow['Entladeregion'].str.contains("XX", case=False, na=False)]

    # convert the last character to an integer
    traffic_flow["nuts_level"] = traffic_flow["nuts_level"].astype(int)

    traffic_flow = traffic_flow[traffic_flow.columns.drop(list(traffic_flow.filter(regex='^ZS_')))]
    traffic_flow = traffic_flow.drop(columns=["Satzart", 'Hauptverkehrsbeziehung', 'Inlands_km', 'Tonnen', 'Tkm',
                                              'Inlands_tkm', 'Fahrzeugdatensaetze', "Kilometer"])
    traffic_flow = traffic_flow.rename(columns={"Beladeregion": "loading_region",
                                                "Entladeregion": "unloading_region",
                                                "Fahrten": "num_tours",
                                                "Jahr": "year"})

    # add a column indicating that German data is used
    traffic_flow["base_region"] = "DE"

    # remove traffic flow with loading and unloading in the same region since it is not relevant for hub-to-hub
    traffic_flow = traffic_flow[traffic_flow["loading_region"] != traffic_flow["unloading_region"]]

    # Match the database column order.
    traffic_flow = traffic_flow[['year', 'base_region', 'loading_region', 'unloading_region',
                                 'nuts_level', 'num_tours']]

    push_df_to_db("push_traffic_flow", traffic_flow, params=None)

    return traffic_flow


@cache.cache
def get_average_load_weight(reference_year) -> float:
    kba_data = read_in_kba_df(reference_year)
    kba_data["payload_per_tour"] = kba_data["Tonnen"] / kba_data["Fahrten"]  # [t]
    average_load_weight = kba_data["payload_per_tour"].mean() * 1000  # [kg]
    return average_load_weight


if __name__ == '__main__':
    get_average_load_weight(reference_year=2024)
    read_in_02_european_freight_traffic_flow_kba(reference_year=2024)
