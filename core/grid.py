"""Validate domain settings and align raster layers on a common meter grid."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
import yaml
from pyproj import CRS, Transformer
from rasterio.merge import merge
from rasterio.transform import Affine, rowcol, xy
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import Window


_FORMATS = {
    "continuous": ("float32", np.nan, Resampling.bilinear),
    "categorical": ("int32", -1, Resampling.nearest),
}
_MEMORY_LIMIT_BYTES = 2_000_000_000


def _layer_files(path: str) -> tuple[Path, ...]:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Layer path must name a GeoTIFF or a folder of GeoTIFFs.")
    source = Path(path).expanduser().resolve()
    candidates = source.iterdir() if source.is_dir() else (source,)
    files = tuple(sorted(file for file in candidates if file.is_file()
                         and file.suffix.lower() in {".tif", ".tiff"}))
    if not files:
        raise ValueError(f"No GeoTIFF files found at layer path {source}.")
    return files


def load_config(config_path: str | Path) -> dict:
    """Load YAML and validate the layer, grid, category set, and evidence settings."""
    config_path = Path(config_path)
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Cannot read config {config_path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}.")

    layers = config.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError("Configure at least one layer under 'layers'.")
    layer_names = set()
    for layer in layers:
        if not isinstance(layer, dict) or not isinstance(layer.get("name"), str) or not layer["name"]:
            raise ValueError("Each layer must have a nonempty name.")
        name = layer["name"]
        if name in layer_names:
            raise ValueError(f"Duplicate layer name {name!r}.")
        layer_names.add(name)
        kind = layer.get("kind")
        if not isinstance(kind, str) or kind not in _FORMATS:
            raise ValueError(f"Layer {name!r} has an unknown kind. Use 'continuous' or 'categorical'.")
        try:
            _layer_files(layer.get("path"))
        except ValueError as error:
            raise ValueError(f"Layer {name!r}: {error}") from error
        override = layer.get("nodata")
        if override is not None and (isinstance(override, bool) or not isinstance(override, (int, float))):
            raise ValueError(f"Layer {name!r} nodata must be a number or null.")

    grid = config.get("grid")
    reference_name = grid.get("reference_layer") if isinstance(grid, dict) else None
    if not isinstance(reference_name, str) or reference_name not in layer_names:
        raise ValueError("grid.reference_layer must name one of the configured layers.")
    categories = config.get("categories")
    names = categories.get("names") if isinstance(categories, dict) else None
    if not isinstance(names, list) or len(names) < 2:
        raise ValueError("Configure at least two category names under 'categories.names'.")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Category names must be nonempty strings.")
    if len(set(names)) != len(names):
        raise ValueError("Category names must be unique.")
    if not isinstance(categories.get("ordered"), bool):
        raise ValueError("categories.ordered must be true or false.")

    evidence = config.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError("Configure 'evidence' with a module or enable 'evidence.use_mock'.")
    if evidence.get("use_mock") is not True:
        module = evidence.get("module")
        if not isinstance(module, str) or not (config_path.parent / module).is_file():
            raise ValueError(f"Evidence module {module!r} is missing in {config_path.parent}.")
    return config


@dataclass(frozen=True)
class Grid:
    shape: tuple[int, int]
    transform: Affine
    crs: CRS
    _from_lonlat: Transformer = field(init=False, repr=False, compare=False)
    _to_lonlat: Transformer = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_from_lonlat", Transformer.from_crs(4326, self.crs, always_xy=True))
        object.__setattr__(self, "_to_lonlat", Transformer.from_crs(self.crs, 4326, always_xy=True))

    @property
    def pixel_size_m(self) -> tuple[float, float]:
        return (float(np.hypot(self.transform.a, self.transform.d)),
                float(np.hypot(self.transform.b, self.transform.e)))

    def lonlat_to_xy(self, lon, lat):
        return self._from_lonlat.transform(lon, lat, errcheck=True)

    def lonlat_to_rowcol(self, lon, lat):
        x, y = self.lonlat_to_xy(lon, lat)
        return rowcol(self.transform, x, y)

    def rowcol_to_lonlat(self, row, col):
        x, y = xy(self.transform, row, col)
        return self._to_lonlat.transform(x, y, errcheck=True)

    def row_window(self, start: int, stop: int) -> "Grid":
        """Return the grid for a full-width slice of rows."""
        return replace(self, shape=(stop - start, self.shape[1]),
                       transform=self.transform * Affine.translation(0, start))


@dataclass
class AlignedLayer:
    kind: str
    files: tuple[Path, ...]
    original_crs: str
    original_pixel_size: tuple[float, float]
    _data: np.ndarray | rasterio.io.DatasetReader = field(repr=False)
    valid_fraction: float = 0.0
    reference_coverage: float = 0.0

    def read(self, window: Window | None = None) -> np.ndarray:
        if isinstance(self._data, np.ndarray):
            return self._data if window is None else self._data[window.toslices()]
        return self._data.read(1, window=window)

    def valid_mask(self, values: np.ndarray) -> np.ndarray:
        return np.isfinite(values) if self.kind == "continuous" else values != -1


def _normalize_tile(path: Path, destination: Path, kind: str, override: float | None) -> None:
    dtype, nodata, _ = _FORMATS[kind]
    with rasterio.open(path) as source:
        if source.crs is None:
            raise ValueError(f"Layer file {path} has no CRS.")
        if source.count != 1:
            raise ValueError(f"Layer file {path} must contain exactly one raster band.")
        profile = dict(driver="GTiff", width=source.width, height=source.height,
                       count=1, crs=source.crs, transform=source.transform, dtype=dtype,
                       nodata=nodata, tiled=True, BIGTIFF="IF_SAFER")
        with rasterio.open(destination, "w", **profile) as target:
            for _, window in target.block_windows(1):
                values = source.read(1, window=window, masked=override is None)
                valid = np.isfinite(np.asarray(values))
                if override is None:
                    valid &= ~np.ma.getmaskarray(values)
                else:
                    valid &= values != override
                selected = np.asarray(values)[valid]
                if kind == "categorical":
                    limits = np.iinfo(np.int32)
                    if (np.any(selected < limits.min) or np.any(selected > limits.max)
                            or np.any(selected != np.trunc(selected)) or np.any(selected == -1)):
                        raise ValueError(f"Layer file {path} has class codes that cannot be stored as int32 with -1 reserved.")
                normalized = np.full(values.shape, nodata, dtype=dtype)
                normalized[valid] = selected
                target.write(normalized, 1, window=window)


def _mosaic(files: tuple[Path, ...], folder: Path, kind: str, override: float | None) -> Path:
    folder.mkdir()
    normalized = []
    for index, path in enumerate(files):
        destination = folder / f"tile_{index}.tif"
        _normalize_tile(path, destination, kind, override)
        normalized.append(destination)
    if len(normalized) == 1:
        return normalized[0]

    dtype, nodata, resampling = _FORMATS[kind]
    destination = folder / "mosaic.tif"
    merge(normalized, nodata=nodata, dtype=dtype, resampling=resampling,
          dst_path=destination, dst_kwds={"tiled": True, "BIGTIFF": "IF_SAFER"})
    for path in normalized:
        path.unlink()
    return destination


def _reference_grid(reference, working_crs: str) -> Grid:
    source_crs = CRS.from_user_input(reference.crs)
    crs = source_crs
    if working_crs != "auto":
        crs = CRS.from_user_input(working_crs)
    elif source_crs.is_geographic:
        x, y = reference.transform * (reference.width / 2, reference.height / 2)
        lon, lat = Transformer.from_crs(source_crs, 4326, always_xy=True).transform(x, y)
        zone = min(60, max(1, int((lon + 180) // 6) + 1))
        crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)

    if not crs.is_projected or any(axis.unit_conversion_factor != 1 for axis in crs.axis_info):
        raise ValueError("Set grid.working_crs to a projected CRS with meter units.")
    if crs == source_crs:
        return Grid(reference.shape, reference.transform, crs)
    transform, width, height = calculate_default_transform(
        reference.crs, crs, reference.width, reference.height, *reference.bounds)
    return Grid((height, width), transform, crs)


def _align(source, grid: Grid, kind: str, destination) -> None:
    _, nodata, resampling = _FORMATS[kind]
    reproject(rasterio.band(source, 1), destination, src_nodata=nodata,
              dst_transform=grid.transform, dst_crs=grid.crs, dst_nodata=nodata,
              resampling=resampling)


def _measure_coverage(layers: dict[str, AlignedLayer], reference_name: str, grid: Grid) -> None:
    valid_counts = dict.fromkeys(layers, 0)
    covered_counts = dict.fromkeys(layers, 0)
    reference = layers[reference_name]
    height, width = grid.shape
    rows_per_window = max(1, 1_000_000 // width)
    for row in range(0, height, rows_per_window):
        window = Window(0, row, width, min(height - row, rows_per_window))
        reference_valid = reference.valid_mask(reference.read(window))
        for name, layer in layers.items():
            valid = reference_valid if name == reference_name else layer.valid_mask(layer.read(window))
            valid_counts[name] += np.count_nonzero(valid)
            covered_counts[name] += np.count_nonzero(valid & reference_valid)
    reference_count = valid_counts[reference_name]
    for name, layer in layers.items():
        layer.valid_fraction = valid_counts[name] / (height * width)
        layer.reference_coverage = covered_counts[name] / reference_count if reference_count else 0.0


@contextmanager
def load_layers(config: dict) -> Iterator[tuple[Grid, dict[str, AlignedLayer]]]:
    """Yield the common grid and aligned layers, releasing scratch files on exit."""
    reference_name = config["grid"]["reference_layer"]
    working_crs = config["grid"].get("working_crs", "auto")
    with TemporaryDirectory(prefix="classifier-grid-") as temporary, ExitStack() as opened:
        scratch = Path(temporary)
        mosaics = {}
        for index, layer in enumerate(config["layers"]):
            files = _layer_files(layer["path"])
            mosaic = _mosaic(files, scratch / str(index), layer["kind"], layer.get("nodata"))
            mosaics[layer["name"]] = (files, mosaic)

        with rasterio.open(mosaics[reference_name][1]) as reference:
            grid = _reference_grid(reference, working_crs)
        height, width = grid.shape
        use_disk = exceeds_memory_limit(grid, len(mosaics))
        aligned = {}
        for index, layer in enumerate(config["layers"]):
            name, kind = layer["name"], layer["kind"]
            files, mosaic = mosaics[name]
            dtype, nodata, _ = _FORMATS[kind]
            with rasterio.open(mosaic) as source:
                if use_disk:
                    path = scratch / f"aligned_{index}.tif"
                    with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                                       count=1, dtype=dtype, nodata=nodata, crs=grid.crs,
                                       transform=grid.transform, tiled=True, BIGTIFF="IF_SAFER") as target:
                        _align(source, grid, kind, rasterio.band(target, 1))
                    data = opened.enter_context(rasterio.open(path))
                else:
                    data = np.empty(grid.shape, dtype=dtype)
                    _align(source, grid, kind, data)
                aligned[name] = AlignedLayer(kind, files, source.crs.to_string(), source.res, data)
        _measure_coverage(aligned, reference_name, grid)
        yield grid, aligned


def exceeds_memory_limit(grid: Grid, layer_count: int) -> bool:
    height, width = grid.shape
    return height * width * layer_count * 4 > _MEMORY_LIMIT_BYTES


def format_grid_summary(grid: Grid, layers: dict[str, AlignedLayer]) -> str:
    """Return original layer metadata and coverage for the interface to display."""
    dx, dy = grid.pixel_size_m
    height, width = grid.shape
    lines = [f"Grid {width} x {height}, {grid.crs.to_string()}, {dx:g} x {dy:g} m pixels"]
    for name, layer in layers.items():
        original_dx, original_dy = layer.original_pixel_size
        lines.append(f"  {name} ({layer.kind}) | {layer.original_crs} | "
                     f"original pixels {original_dx:g} x {original_dy:g} | {layer.valid_fraction:.1%} valid")
        if layer.reference_coverage < 0.5:
            lines.append(f"  WARNING: {name} covers {layer.reference_coverage:.1%} of the valid reference area.")
    return "\n".join(lines)
