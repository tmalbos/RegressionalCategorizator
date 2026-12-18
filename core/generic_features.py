"""Neighborhood features that apply to any aligned layer."""

from collections.abc import Iterator

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.signal import fftconvolve


CONTINUOUS_STATS = ("mean", "std", "min", "max", "range", "anom")
CATEGORICAL_STATS = ("share", "dominant", "diversity")


def pixel_radii(pixel_size_m: tuple[float, float], radius_m: float) -> tuple[int, int]:
    dx, dy = pixel_size_m
    return int(np.ceil(radius_m / dx)), int(np.ceil(radius_m / dy))


def circular_footprint(pixel_size_m: tuple[float, float], radius_m: float) -> np.ndarray:
    """Sample a circle using radii rounded up along each grid axis."""
    rx, ry = pixel_radii(pixel_size_m, radius_m)
    y, x = np.ogrid[-ry:ry + 1, -rx:rx + 1]
    return (x * ry) ** 2 + (y * rx) ** 2 <= (rx * ry) ** 2


def _local_support(valid: np.ndarray, footprint: np.ndarray):
    size = int(footprint.sum())
    kernel = footprint.astype(np.float64) / size
    counts = _local_count(valid, kernel, size)
    enough = counts >= (4 * size + 4) // 5
    return kernel, size, counts, enough


def _local_count(mask: np.ndarray, kernel: np.ndarray, size: int) -> np.ndarray:
    # Recover integer counts so round-off cannot affect validity or tied classes.
    counts = np.rint(fftconvolve(mask, kernel, mode="same") * size)
    return np.maximum(counts, 0, out=counts)


def _local_average(values, kernel, size, counts, enough):
    total = fftconvolve(values, kernel, mode="same") * size
    return np.divide(total, counts, out=np.full(values.shape, np.nan), where=enough)


def circular_mean(values: np.ndarray, pixel_size_m: tuple[float, float], radius_m: float) -> np.ndarray:
    """Average valid values within a circular footprint, requiring 80% coverage."""
    footprint = circular_footprint(pixel_size_m, radius_m)
    valid = np.isfinite(values)
    kernel, size, counts, enough = _local_support(valid, footprint)
    return _local_average(np.where(valid, values, 0), kernel, size, counts, enough).astype(np.float32)


def _local_extreme(values, valid, enough, footprint, stat):
    filter_values, combine, fill = ((minimum_filter, np.minimum, np.inf) if stat == "min"
                                    else (maximum_filter, np.maximum, -np.inf))
    source = np.where(valid, values, fill)
    if footprint.sum() <= 225:
        result = filter_values(source, footprint=footprint, mode="constant", cval=fill)
    else:
        # Partition the circular footprint into rectangles of equal-width rows.
        # Rectangular filters are separable, even when the circle is very large.
        ry = footprint.shape[0] // 2
        widths = footprint.sum(axis=1)
        boundaries = np.r_[0, np.flatnonzero(np.diff(widths)) + 1, len(widths)]
        result = np.full_like(source, fill)
        padded = np.pad(source, ((ry, ry), (0, 0)), constant_values=fill)
        height = len(source)
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            center = (start + stop) // 2
            if center > ry:
                break
            rectangle = np.ones((stop - start, widths[start]), dtype=bool)
            filtered = filter_values(padded, footprint=rectangle, mode="constant", cval=fill)
            combine(result, filtered[center:center + height], out=result)
            if center < ry:
                opposite = 2 * ry - center + (1 - (stop - start) % 2)
                combine(result, filtered[opposite:opposite + height], out=result)
    result[~enough] = np.nan
    return result


def continuous_features(values, footprint, stats) -> Iterator[tuple[str, np.ndarray]]:
    valid = np.isfinite(values)
    kernel, size, counts, enough = _local_support(valid, footprint)
    if stats & {"mean", "std", "anom"}:
        safe = np.where(valid, values, 0).astype(np.float64)
        mean = _local_average(safe, kernel, size, counts, enough)
        if "mean" in stats:
            yield "mean", mean.astype(np.float32)
        if "std" in stats:
            squared_mean = _local_average(safe ** 2, kernel, size, counts, enough)
            yield "std", np.sqrt(np.maximum(squared_mean - mean ** 2, 0)).astype(np.float32)
        if "anom" in stats:
            yield "anom", (values - mean).astype(np.float32)

    extremes = {}
    for stat in ("min", "max"):
        if stat in stats or "range" in stats:
            extremes[stat] = _local_extreme(values, valid, enough, footprint, stat)
            if stat in stats:
                yield stat, extremes[stat]
    if "range" in stats:
        yield "range", extremes["max"] - extremes["min"]


def categorical_features(values, footprint, class_ids, stats) -> Iterator[tuple[str, np.ndarray]]:
    kernel, size, counts, enough = _local_support(values != -1, footprint)
    need_dominant = "dominant" in stats
    need_diversity = "diversity" in stats
    if need_dominant:
        dominant = np.full(values.shape, -1, dtype=np.int32)
        maximum_count = np.zeros(values.shape)
    if need_diversity:
        entropy = np.zeros(values.shape)

    for class_id in class_ids:
        share_name = f"share_{class_id}"
        if share_name not in stats and not (need_dominant or need_diversity):
            continue
        count = _local_count(values == class_id, kernel, size)
        if need_dominant:
            better = (count > maximum_count) & enough
            dominant[better] = class_id
            maximum_count[better] = count[better]
        if need_diversity or share_name in stats:
            share = np.divide(count, counts, out=np.zeros_like(count), where=enough)
            if need_diversity:
                positive = share > 0
                entropy[positive] -= share[positive] * np.log(share[positive])
            if share_name in stats:
                share[~enough] = np.nan
                yield share_name, share.astype(np.float32)

    if need_dominant:
        yield "dominant", dominant
    if need_diversity:
        entropy[~enough] = np.nan
        yield "diversity", entropy.astype(np.float32)
