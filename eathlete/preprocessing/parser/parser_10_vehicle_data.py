"""Interpolate truck energy consumption from vehicle measurements."""

from eathlete.filepaths_config import RAW_DATA_DIR

import numpy as np
from scipy.interpolate import interp1d
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=1)
def _get_vehicle_energy_interpolator():
    path = Path(RAW_DATA_DIR, "10_Vehicle_Data_Schneider")
    x = np.load(Path(path, 'gvw.npy'))
    y = np.load(Path(path, 'energy_gvw.npy'))

    return interp1d(x, y, kind='linear', fill_value="extrapolate")


def sample_vehicle_energy_consumption(vehicle_weight):
    return float(_get_vehicle_energy_interpolator()(vehicle_weight))
