from eathlete.fleet_simulation.params import FACTOR_KWH_TO_JOULE

import math
import pandas as pd
from datetime import timedelta


def round_dynamically(val):
    """
    Round floating-point values based on their magnitude.

    For example, 123.456 becomes 123.46 and 0.001234 becomes 0.00123.

    :param val: Value to round.
    :return: Value rounded to two decimal places at magnitudes of at least one, or three significant digits for smaller values. Zero, non-finite floats, and non-floats are returned as supplied.
    """
    if not isinstance(val, float) or val == 0 or not math.isfinite(val):
        return val

    if abs(val) >= 1:
        return round(val, 2)

    num_decimals = -int(math.floor(math.log10(abs(val)))) + 2
    return round(val, num_decimals)


def seconds_to_timestamp(seconds, base_timestamp):
    timestamp = base_timestamp + timedelta(seconds=seconds)
    return timestamp


def timestamp_to_matsim_time(timestamp, sim_start_date):
    """
    Format an absolute time relative to the start of the simulation.

    :param timestamp: Datetime to convert.
    :param sim_start_date: Simulation start datetime.
    :return: Elapsed time as HH:MM:SS. Hours may exceed 24.
    """

    delta = timestamp - sim_start_date
    total_seconds = int(delta.total_seconds())
    scaled_seconds = total_seconds

    hours = scaled_seconds // 3600
    minutes = (scaled_seconds % 3600) // 60
    seconds = scaled_seconds % 60

    return f"{hours:02}:{minutes:02}:{seconds:02}"


def seconds_to_matsim_duration(seconds):
    """
    Round a duration up to a whole minute for MATSim.

    :param seconds: Duration in seconds.
    :return: Rounded duration as HH:MM:SS.
    """
    seconds = int(math.ceil(seconds / 60) * 60)

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = 0

    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def round_to_timestep_seconds(seconds, timestep_size):
    """
    Round a time up to a simulation timestep boundary.

    :param seconds: Elapsed time in seconds.
    :param timestep_size: Length of one timestep in seconds.
    :return: Rounded time in seconds. Values already on a boundary stay there.
    """
    rounded_seconds = math.ceil(seconds / timestep_size) * timestep_size
    return rounded_seconds


def energy_to_soc(energy_ws, battery_capacity_kwh):
    """
    Convert stored energy to a fraction of battery capacity.

    :param energy_ws: Stored energy in watt-seconds.
    :param battery_capacity_kwh: Battery capacity in kilowatt-hours.
    :return: State of charge as an unclamped fraction.
    """
    energy_kwh = energy_ws * (1/FACTOR_KWH_TO_JOULE)
    soc = energy_kwh/battery_capacity_kwh
    return soc

def joule_to_kwh(energy_joule):
    """
    Convert joules to kilowatt-hours.

    :param energy_joule: Energy in joules.
    :return: Equivalent energy in kilowatt-hours.
    """
    return energy_joule * (1/FACTOR_KWH_TO_JOULE)

def inclusive_range(start, stop, step):
    """
    Build a range with its exclusive bound one step past stop.

    :param start: First value.
    :param stop: Target endpoint.
    :param step: Nonzero increment.
    :return: Range that includes stop if aligned with step and may pass it otherwise.
    """
    return range(start, stop + step, step)

def absorb_nan(value):
    return 0 if pd.isna(value) else value
