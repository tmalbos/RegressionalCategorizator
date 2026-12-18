"""Sample valid grid pixels and persist the candidate pool and point status."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .grid import Grid
from .registry import Feature, read_cached_features


_POINT_COLUMNS = ("point_id", "lon", "lat", "row", "col")
_WINDOW_PIXELS = 1_000_000


@dataclass(frozen=True)
class PoolRun:
    points: pd.DataFrame
    path: Path
    loaded: bool
    requested_size: int


def pool_settings(config: dict) -> tuple[int, int]:
    """Read and validate the settings that determine the sample."""
    settings = config.get("pool")
    if not isinstance(settings, dict):
        raise ValueError("Configure 'pool' as a mapping.")
    size, seed = settings.get("size"), settings.get("seed")
    if type(size) is not int or size < 1:
        raise ValueError("pool.size must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("pool.seed must be a nonnegative integer.")
    return size, seed


def _digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def valid_pixels(arrays: dict, start: int, stop: int, width: int) -> np.ndarray:
    """Identify pixels with a valid value for every feature in the row window."""
    valid = np.ones((stop - start, width), dtype=bool)
    for kind, array in arrays.values():
        values = array[start:stop]
        valid &= np.isfinite(values) if kind == "continuous" else values != -1
    return valid


def _sample_pixels(grid: Grid, arrays: dict, size: int, seed: int) -> np.ndarray:
    height, width = grid.shape
    rows = max(1, _WINDOW_PIXELS // width)
    starts = range(0, height, rows)
    counts = [
        np.count_nonzero(valid_pixels(arrays, start, min(start + rows, height), width))
        for start in starts
    ]
    offsets = np.cumsum([0, *counts], dtype=np.int64)

    # Sample ranks in the combined valid pixels, giving every pixel the same chance.
    total = int(offsets[-1])
    ranks = np.sort(np.random.default_rng(seed).choice(total, min(size, total), replace=False))
    pixels = np.empty(ranks.size, dtype=np.int64)
    bounds = np.searchsorted(ranks, offsets)
    for index, start in enumerate(starts):
        first, last = bounds[index:index + 2]
        if first < last:
            valid = valid_pixels(arrays, start, min(start + rows, height), width)
            pixels[first:last] = start * width + np.flatnonzero(valid)[ranks[first:last] - offsets[index]]
    return pixels


def _sample_points(grid: Grid, features: dict[str, Feature], size: int, seed: int,
                   grid_key: str) -> pd.DataFrame:
    arrays = {name: (feature.kind, feature.read()) for name, feature in features.items()}
    pixels = _sample_pixels(grid, arrays, size, seed)
    row, col = np.divmod(pixels, grid.shape[1])
    lon, lat = grid.rowcol_to_lonlat(row, col) if pixels.size else ([], [])
    # IDs follow pixels across samples on the same grid, and exclude other grids.
    return pd.DataFrame({
        "point_id": pd.Series([f"{grid_key[:16]}-{pixel}" for pixel in pixels], dtype="str"),
        "lon": np.asarray(lon, dtype=np.float64),
        "lat": np.asarray(lat, dtype=np.float64),
        "row": row,
        "col": col,
        **{name: array[row, col] for name, (_, array) in arrays.items()},
    })


def _file_identity(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino]


def _pool_key(grid_key: str, size: int, seed: int, features: dict[str, Feature]) -> str:
    return _digest([grid_key, size, seed,
                    [(name, feature.kind, feature.cache_key) for name, feature in features.items()]])


def _grid_key(grid: Grid) -> str:
    key = [grid.shape, list(grid.transform)[:6], grid.crs.to_wkt()]
    if grid.regions:
        key.append([region.metadata() for region in grid.regions])
    return _digest(key)


def load_prepared_pool(output_dir: Path, config: dict) -> tuple[pd.DataFrame, Grid, dict[str, Feature]]:
    """Load the saved sample and its feature grid without reopening input rasters."""
    try:
        metadata = json.loads((output_dir / "pool_cache.json").read_text(encoding="utf-8"))
        filename = metadata["file"]
        if filename not in ("pool.csv", "pool.parquet"):
            raise ValueError("Unexpected pool filename.")
        path = output_dir / filename
        if metadata["identity"] != _file_identity(path):
            raise ValueError("The pool file does not match its cache metadata.")
        if path.suffix == ".parquet":
            points = pd.read_parquet(path)
        else:
            points = pd.read_csv(path, dtype={"point_id": "str"}, float_precision="round_trip")
        if not set(_POINT_COLUMNS).issubset(points.columns):
            raise ValueError("The pool is missing required columns.")
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        raise ValueError(f"Cannot read the saved pool in {output_dir}. Run init again.") from error
    names = [name for name in points.columns if name not in _POINT_COLUMNS]
    base_names = {layer["name"] for layer in config["layers"]} if config.get("features", {}).get("raw_layers", True) else set()
    if not base_names.issubset(names):
        raise ValueError("The configured layers have changed. Run init again.")
    grid, features = read_cached_features(output_dir, names, base_names)
    if metadata["key"] != _pool_key(_grid_key(grid), *pool_settings(config), features):
        raise ValueError("The saved pool does not match the configured sample or feature cache. Run init again.")
    for name, feature in features.items():
        points[name] = points[name].astype("float32" if feature.kind == "continuous" else "int32")
    return points, grid, features


def _read_cached_pool(output_dir: Path, key: str,
                      features: dict[str, Feature]) -> tuple[pd.DataFrame, Path] | None:
    try:
        metadata = json.loads((output_dir / "pool_cache.json").read_text(encoding="utf-8"))
        if metadata["key"] != key or metadata["file"] not in ("pool.csv", "pool.parquet"):
            return None
        path = output_dir / metadata["file"]
        if metadata["identity"] != _file_identity(path):
            return None
        if path.suffix == ".parquet":
            points = pd.read_parquet(path)
        else:
            dtypes = {"point_id": "str", "lon": "float64", "lat": "float64",
                      "row": "int64", "col": "int64"}
            dtypes.update({name: "int32" if feature.kind == "categorical" else "float32"
                           for name, feature in features.items()})
            points = pd.read_csv(path, dtype=dtypes, float_precision="round_trip")
    except (OSError, ValueError, TypeError, KeyError, ImportError):
        return None
    return points, path


def _sync_status(path: Path, point_ids: pd.Series, temporary: Path) -> None:
    current = pd.Series("unseen", index=pd.Index(point_ids, name="point_id"), name="status", dtype="str")
    if path.exists():
        saved = pd.read_csv(path, dtype="str", index_col="point_id")["status"]
        # Keep prior decisions even if a changed sample temporarily drops those pixels.
        decided = saved[saved != "unseen"]
        current.update(decided)
        current = pd.concat([current, decided[~decided.index.isin(current.index)]])
        if current.equals(saved):
            return
    target = temporary / path.name
    current.to_csv(target)
    target.replace(path)


def build_pool(output_dir: Path, grid: Grid, features: dict[str, Feature],
               size: int, seed: int) -> PoolRun:
    """Load a matching pool or sample and persist a new one without checking evidence."""
    collisions = set(_POINT_COLUMNS).intersection(features)
    if collisions:
        raise ValueError(f"Feature names reserved for pool columns: {', '.join(sorted(collisions))}.")
    grid_key = _grid_key(grid)
    key = _pool_key(grid_key, size, seed, features)
    output_dir.mkdir(parents=True, exist_ok=True)
    cached = _read_cached_pool(output_dir, key, features)
    status_path = output_dir / "point_status.csv"
    with TemporaryDirectory(prefix=".pool-", dir=output_dir) as temporary:
        temporary = Path(temporary)
        if cached is not None:
            points, path = cached
            _sync_status(status_path, points["point_id"], temporary)
            return PoolRun(points, path, loaded=True, requested_size=size)

        points = _sample_points(grid, features, size, seed, grid_key)
        target = temporary / "pool.parquet"
        try:
            points.to_parquet(target, index=False)
        except ImportError:
            target = temporary / "pool.csv"
            points.to_csv(target, index=False)

        metadata = temporary / "pool_cache.json"
        metadata.write_text(json.dumps({"key": key, "file": target.name,
                                        "identity": _file_identity(target)}, indent=2), encoding="utf-8")
        path = output_dir / target.name
        target.replace(path)
        _sync_status(status_path, points["point_id"], temporary)
        metadata.replace(output_dir / metadata.name)
        path.with_suffix(".csv" if path.suffix == ".parquet" else ".parquet").unlink(missing_ok=True)
    return PoolRun(points, path, loaded=False, requested_size=size)
