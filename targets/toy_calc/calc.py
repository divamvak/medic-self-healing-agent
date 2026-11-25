"""Tiny module used as a 'patient' for Medic. Contains ONE planted bug."""


def moving_average(values: list[float], window: int) -> list[float]:
    """Simple moving average.

    Returns one average per full window, i.e. len(values) - window + 1 items.
    """
    if window <= 0:
        raise ValueError("window must be positive")
    if window > len(values):
        return []

    result = []
    for i in range(len(values) - window):
        result.append(sum(values[i : i + window]) / window)
    return result
