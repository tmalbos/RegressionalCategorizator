"""Discover feature functions, compute feature arrays, and reuse cached results."""

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from inspect import getsource, isfunction
import json
import linecache
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from pyproj import CRS
from rasterio.transform import Affine
from rasterio.windows import Window

from . import generic_features as generic
from .grid import AlignedLayer, Grid, exceeds_memory_limit


_DTYPES = {"continuous": np.dtype("float32"), "categorical": np.dtype("int32")}
_LAYER_NAMES = ContextVar("feature_input_layer_names", default=None)
_WINDOW_PIXELS = 1_000_000


@dataclass(frozen=True)
class _Definition:
    name: str
    inputs: tuple[str, ...]
    per_radius: bool
    output_kind: str
    function: Callable


def feature(name, inputs, per_radius=False, output_kind="continuous", is_base=False):
    """Register a domain function for discovery from a configured module."""
    if not isinstance(name, str) or not name or type(per_radius) is not bool or ("{R}" in name) != per_radius:
        raise ValueError("Use {R} in a feature name exactly when per_radius is true.")
    if not isinstance(output_kind, str) or output_kind not in _DTYPES:
        raise ValueError(f"Feature {name!r} has unknown output kind {output_kind!r}.")
    if is_base:
        raise ValueError("Only raw layers can be base features.")
    if not isinstance(inputs, (list, tuple)) or any(not isinstance(layer, str) for layer in inputs):
        raise ValueError(f"Feature {name!r} needs a list of input layer names.")
    inputs = tuple(inputs)
    layer_names = _LAYER_NAMES.get()
    if layer_names is not None:
        missing = sorted(set(inputs).difference(layer_names))
        if missing:
            raise ValueError(f"Feature {name!r} uses unknown input layers: {', '.join(missing)}.")

    def decorate(function):
        function._feature_definition = _Definition(name, inputs, per_radius, output_kind, function)
        return function

    return decorate


@dataclass(frozen=True)
class Feature:
    name: str
    kind: str
    is_base: bool
    path: Path
    cache_key: str

    def read(self) -> np.ndarray:
        """Open the cached 2D array as a read-only memory map."""
        return np.load(self.path, mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True)
class FeatureRun:
    features: dict[str, Feature]
    loaded: int
    computed: int
    warnings: tuple[str, ...]


def _domain_definitions(config_path, modules, layer_names) -> Iterator[_Definition]:
    for filename in modules:
        path = (Path(config_path).parent / filename).resolve()
        if not path.is_file():
            raise ValueError(f"Configured feature module is missing: {path}.")
        spec = spec_from_file_location(f"_domain_features_{uuid4().hex}", path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot load feature module {path}.")
        module = module_from_spec(spec)
        token = _LAYER_NAMES.set(layer_names)
        sys.modules[spec.name] = module
        try:
            linecache.cache.pop(str(path), None)
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
            for function in dict.fromkeys(
                value for value in vars(module).values()
                if isfunction(value) and value.__module__ == spec.name
            ):
                definition = getattr(function, "_feature_definition", None)
                if definition is not None:
                    yield definition
        finally:
            _LAYER_NAMES.reset(token)
            del sys.modules[spec.name]


def _function_sources(function, seen=None) -> list[str]:
    """Include local helpers so editing a calculation invalidates its callers."""
    seen = set() if seen is None else seen
    if function in seen:
        return []
    seen.add(function)
    sources = [getsource(function)]
    for name in function.__code__.co_names:
        helper = function.__globals__.get(name)
        if isfunction(helper) and helper.__module__ in {function.__module__, generic.__name__}:
            sources.extend(_function_sources(helper, seen))
    return sources


def _radii(settings) -> tuple[int | float, ...]:
    radii = settings.get("radii_m", [])
    if not isinstance(radii, list) or any(
        type(radius) not in (int, float) or not np.isfinite(radius) or radius <= 0
        for radius in radii
    ):
        raise ValueError("features.radii_m must be a list of positive distances in meters.")
    return tuple(dict.fromkeys(int(radius) if int(radius) == radius else radius for radius in radii))


def _class_counts(layer: AlignedLayer, grid: Grid) -> Counter:
    counts = Counter()
    height, width = grid.shape
    rows = max(1, _WINDOW_PIXELS // width)
    for start in range(0, height, rows):
        window = Window(0, start, width, min(rows, height - start))
        ids, frequencies = np.unique(layer.read(window), return_counts=True)
        counts.update(dict(zip(map(int, ids), map(int, frequencies))))
    counts.pop(-1, None)
    return counts


def _array_identity(path: Path) -> dict:
    stat = path.stat()
    return {"size": stat.st_size, "modified_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def _has_cache(feature_file: Feature, metadata: dict) -> bool:
    try:
        saved = json.loads(feature_file.path.with_suffix(".json").read_text(encoding="utf-8"))
        return saved == {**metadata, "array": _array_identity(feature_file.path)}
    except (OSError, ValueError):
        return False


def read_cached_features(output_dir: Path, names: list[str], base_names: set[str]
                         ) -> tuple[Grid, dict[str, Feature]]:
    """Recover the grid and feature descriptors used by the saved pool."""
    if not names:
        raise ValueError("The saved pool has no features. Run init again.")
    grid_metadata = None
    features = {}
    for name in names:
        path = output_dir / "feature_cache" / f"{name}.npy"
        try:
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if metadata["array"] != _array_identity(path) or metadata["kind"] not in _DTYPES:
                raise ValueError("Feature file does not match its metadata.")
            current_grid = {key: metadata[key] for key in ("shape", "transform", "crs")}
            if grid_metadata is None:
                grid_metadata = current_grid
            if grid_metadata != current_grid:
                raise ValueError("Cached features are on different grids.")
            features[name] = Feature(name, metadata["kind"], name in base_names, path, metadata["key"])
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise ValueError(f"Cannot read the cached feature {name!r}. Run init again.") from error
    grid = Grid(tuple(grid_metadata["shape"]), Affine(*grid_metadata["transform"]),
                CRS.from_wkt(grid_metadata["crs"]))
    return grid, features


def _windows(grid: Grid, windowed: bool, overlap: int):
    height, width = grid.shape
    rows = max(1, _WINDOW_PIXELS // width) if windowed else height
    for start in range(0, height, rows):
        stop = min(height, start + rows)
        top, bottom = max(0, start - overlap), min(height, stop + overlap)
        yield Window(0, top, width, bottom - top), slice(start - top, stop - top)


def _write_features(outputs, calculate, grid, windowed, overlap):
    folder = next(iter(outputs.values()))[0].path.parent
    with TemporaryDirectory(prefix=".write-", dir=folder) as temporary:
        temporary = Path(temporary)
        with ExitStack() as files:
            streams = {}
            for stat, (result, _) in outputs.items():
                stream = files.enter_context((temporary / result.path.name).open("wb", buffering=0))
                np.lib.format.write_array_header_2_0(stream, {
                    "descr": np.lib.format.dtype_to_descr(_DTYPES[result.kind]),
                    "fortran_order": False,
                    "shape": grid.shape,
                })
                streams[stat] = stream
            for window, rows in _windows(grid, windowed, overlap):
                window_grid = grid if window.height == grid.shape[0] else grid.row_window(
                    int(window.row_off), int(window.row_off + window.height))
                read_window = window if windowed else None
                for stat, values in calculate(read_window, window_grid, outputs.keys()):
                    result = outputs[stat][0]
                    dtype = _DTYPES[result.kind]
                    if (not isinstance(values, np.ndarray) or values.shape != window_grid.shape
                            or values.dtype != dtype):
                        raise ValueError(f"Feature {result.name!r} must return a {dtype} array "
                                         f"with shape {window_grid.shape}.")
                    values[rows].tofile(streams[stat])
        for result, metadata in outputs.values():
            array = temporary / result.path.name
            sidecar = result.path.with_suffix(".json")
            temporary_sidecar = temporary / sidecar.name
            temporary_sidecar.write_text(
                json.dumps({**metadata, "array": _array_identity(array)}, indent=2), encoding="utf-8")
            array.replace(result.path)
            temporary_sidecar.replace(sidecar)


def _raw_features(layer, window, grid, stats):
    yield "raw", layer.read(window)


def _generic_features(layer, window, grid, stats, footprint, class_ids):
    values = layer.read(window)
    if layer.kind == "continuous":
        yield from generic.continuous_features(values, footprint, stats)
    else:
        yield from generic.categorical_features(values, footprint, class_ids, stats)


def _domain_features(definition, layers, radius, window, grid, stats):
    inputs = {name: layers[name].read(window) for name in definition.inputs}
    values = (definition.function(inputs, grid, radius) if definition.per_radius
              else definition.function(inputs, grid))
    yield "domain", values


def compute_features(config_path: str | Path, config: dict, grid: Grid,
                     layers: dict[str, AlignedLayer]) -> FeatureRun:
    """Build the configured features from aligned layers and return their cache entries."""
    settings = config.get("features", {})
    if not isinstance(settings, dict):
        raise ValueError("Configure 'features' as a mapping.")
    radii = _radii(settings)
    modules = settings.get("modules", [])
    if not isinstance(modules, list) or any(not isinstance(module, str) for module in modules):
        raise ValueError("features.modules must be a list of Python filenames.")
    definitions = list(_domain_definitions(config_path, modules, layers.keys()))
    disabled_stats = settings.get("generic_disabled_stats", [])
    if not isinstance(disabled_stats, list) or any(not isinstance(stat, str) for stat in disabled_stats):
        raise ValueError("features.generic_disabled_stats must be a list of stat names.")
    use_generic = settings.get("generic_pack", True)
    warnings = []
    generic_radii = []
    pixel_size = grid.pixel_size_m
    for radius in radii if use_generic else ():
        if radius < 2 * max(pixel_size):
            warnings.append(f"Skipped generic radius {radius} m because it is smaller than two pixels.")
        else:
            generic_radii.append(radius)

    cache_dir = Path(config["output_dir"]) / "feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    grid_metadata = {"shape": list(grid.shape), "transform": list(grid.transform)[:6],
                     "crs": grid.crs.to_wkt()}
    layer_settings = {layer["name"]: layer for layer in config["layers"]}
    layer_identities = {
        name: {
            "files": [(str(path), path.stat().st_mtime_ns) for path in layer.files],
            "kind": layer.kind,
            "nodata": layer_settings[name].get("nodata"),
        }
        for name, layer in layers.items()
    }
    features = {}
    names = set()
    computed = 0
    windowed = exceeds_memory_limit(grid, len(layers))
    overlap = max((generic.pixel_radii(pixel_size, radius)[1] for radius in radii), default=0)
    footprints = {}

    def get_footprint(radius):
        if radius not in footprints:
            footprints[radius] = generic.circular_footprint(pixel_size, radius)
        return footprints[radius]

    def build(outputs, inputs, radius, sources, calculate, *, is_base=False, halo=0):
        nonlocal computed
        missing = {}
        for stat, (name, kind) in outputs.items():
            if (name.casefold() in names or name in {".", ".."}
                    or any(character in name for character in '<>:"/\\|?*\0')):
                raise ValueError(f"Duplicate or invalid feature name {name!r}.")
            names.add(name.casefold())
            identity = {"inputs": {layer: layer_identities[layer] for layer in inputs},
                        "radius_m": radius, "source": sources, "stat": stat,
                        "kind": kind, "grid": grid_metadata}
            cache_key = sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
            result = Feature(name, kind, is_base, cache_dir / f"{name}.npy", cache_key)
            features[name] = result
            metadata = {**grid_metadata, "key": cache_key, "kind": kind}
            if not _has_cache(result, metadata):
                missing[stat] = (result, metadata)
        if missing:
            _write_features(missing, calculate, grid, windowed, halo)
            computed += len(missing)

    use_raw = settings.get("raw_layers", True)
    if not isinstance(use_raw, bool):
        raise ValueError("features.raw_layers must be true or false.")
    for name, layer in layers.items() if use_raw else ():
        build({"raw": (name, layer.kind)}, (name,), None, getsource(_raw_features),
              lambda window, grid, stats: _raw_features(layer, window, grid, stats), is_base=True)

    for name, layer in layers.items() if generic_radii else ():
        class_ids = ()
        if layer.kind == "continuous":
            stats = {stat: "continuous" for stat in generic.CONTINUOUS_STATS if stat not in disabled_stats}
            calculate_stats = generic.continuous_features
        else:
            stats = {"dominant": "categorical", "diversity": "continuous"}
            stats = {stat: kind for stat, kind in stats.items() if stat not in disabled_stats}
            if stats or "share" not in disabled_stats:
                counts = _class_counts(layer, grid)
                class_ids = sorted(counts)
                if "share" not in disabled_stats:
                    most_frequent = sorted(counts, key=lambda code: (-counts[code], code))[:15]
                    stats.update((f"share_{code}", "continuous") for code in most_frequent)
            calculate_stats = generic.categorical_features
        if not stats:
            continue
        sources = [*_function_sources(generic.circular_footprint), *_function_sources(calculate_stats)]
        for radius in generic_radii:
            outputs = {stat: (f"{name}__{stat}_{radius}m", kind) for stat, kind in stats.items()}
            build(outputs, (name,), radius, sources,
                  lambda window, grid, stats: _generic_features(
                      layer, window, grid, stats, get_footprint(radius), class_ids),
                  halo=overlap)

    for definition in definitions:
        sources = _function_sources(definition.function)
        for radius in radii if definition.per_radius else (None,):
            name = definition.name.replace("{R}", str(radius))
            build({"domain": (name, definition.output_kind)}, definition.inputs, radius, sources,
                  lambda window, grid, stats: _domain_features(definition, layers, radius, window, grid, stats),
                  # Domain functions may use immediate neighbors before applying the radius.
                  halo=overlap + 1)
    return FeatureRun(features, len(features) - computed, computed, tuple(warnings))
