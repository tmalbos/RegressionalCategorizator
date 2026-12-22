"""Validate domain settings and align raster layers on a common meter grid."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import ceil, isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
import yaml
from pyproj import CRS, Transformer
from rasterio.merge import merge
from rasterio.transform import Affine, array_bounds, from_origin, rowcol, xy
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from rasterio.windows import Window


_FORMATS = {
    "continuous": ("float32", np.nan, Resampling.bilinear),
    "categorical": ("int32", -1, Resampling.nearest),
}
_MEMORY_LIMIT_BYTES = 2_000_000_000
_LONLAT = CRS.from_epsg(4326)
_OUTSIDE = -1e15
_TOUCH_DEGREES = 0.01
_MARGIN_DEGREES = 0.1
_GAP_MARGIN_ROWS = 4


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
    if any(";" in name for name in names):
        raise ValueError("Category names cannot contain ';'.")
    if not isinstance(categories.get("ordered"), bool):
        raise ValueError("categories.ordered must be true or false.")

    rules = config.get("rules", [])
    if not isinstance(rules, list):
        raise ValueError("rules must be a list.")
    rule_names = set()
    for rule in rules:
        name = rule.get("name") if isinstance(rule, dict) else None
        if not isinstance(name, str) or not name:
            raise ValueError("Each rule must have a nonempty name.")
        if name in rule_names:
            raise ValueError(f"Duplicate rule name {name!r}.")
        rule_names.add(name)
        ladder = rule.get("ladder")
        if not isinstance(ladder, dict) or not ladder:
            raise ValueError(f"Rule {name!r} needs a 'ladder' that maps categories to variables.")
        if not categories["ordered"]:
            raise ValueError(f"Rule {name!r} is a ladder, which needs categories.ordered: true.")
        for category, variable in ladder.items():
            if category not in names:
                raise ValueError(f"Rule {name!r} uses {category!r}, which is not a configured category.")
            if category == names[0]:
                raise ValueError(f"Rule {name!r}: {category!r} is the lowest category. It is what remains "
                                 "when no test passes, so give it no test.")
            if not isinstance(variable, str) or not variable:
                raise ValueError(f"Rule {name!r}: the variable for {category!r} must be a name.")

    evidence = config.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError("Configure 'evidence' with a module or enable 'evidence.use_mock'.")
    if evidence.get("use_mock") is not True:
        module = evidence.get("module")
        if not isinstance(module, str) or not (config_path.parent / module).is_file():
            raise ValueError(f"Evidence module {module!r} is missing in {config_path.parent}.")
    return config


@lru_cache(maxsize=None)
def _projector(source: CRS, target: CRS) -> Transformer:
    return Transformer.from_crs(source, target, always_xy=True)


@dataclass(frozen=True)
class Region:
    """One contiguous area on its own meter grid, stacked into a multi-region Grid."""
    name: str
    crs: CRS
    transform: Affine
    shape: tuple[int, int]
    row_start: int

    def metadata(self) -> dict:
        return {"name": self.name, "crs": self.crs.to_wkt(), "transform": list(self.transform)[:6],
                "shape": list(self.shape), "row_start": self.row_start}

    @classmethod
    def from_metadata(cls, data: dict) -> "Region":
        return cls(data["name"], CRS.from_wkt(data["crs"]), Affine(*data["transform"]),
                   tuple(data["shape"]), data["row_start"])


@dataclass(frozen=True)
class Grid:
    """A single meter grid, or several regions stacked into one pixel canvas.

    With regions, transform maps canvas pixels to a plane in meters in which regions are
    separated by empty rows, and every lookup is routed to the region that holds the point.
    """
    shape: tuple[int, int]
    transform: Affine
    crs: CRS
    regions: tuple[Region, ...] = ()
    _from_lonlat: Transformer | None = field(init=False, repr=False, compare=False)
    _to_lonlat: Transformer | None = field(init=False, repr=False, compare=False)
    _region_from_lonlat: tuple = field(init=False, repr=False, compare=False)
    _region_to_lonlat: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        single = not self.regions
        object.__setattr__(self, "_from_lonlat",
                           Transformer.from_crs(4326, self.crs, always_xy=True) if single else None)
        object.__setattr__(self, "_to_lonlat",
                           Transformer.from_crs(self.crs, 4326, always_xy=True) if single else None)
        object.__setattr__(self, "_region_from_lonlat",
                           tuple(_projector(_LONLAT, region.crs) for region in self.regions))
        object.__setattr__(self, "_region_to_lonlat",
                           tuple(_projector(region.crs, _LONLAT) for region in self.regions))

    @property
    def pixel_size_m(self) -> tuple[float, float]:
        return (float(np.hypot(self.transform.a, self.transform.d)),
                float(np.hypot(self.transform.b, self.transform.e)))

    @property
    def area_pixels(self) -> int:
        if not self.regions:
            return self.shape[0] * self.shape[1]
        return sum(region.shape[0] * region.shape[1] for region in self.regions)

    def metadata(self) -> dict:
        data = {"shape": list(self.shape), "transform": list(self.transform)[:6],
                "crs": self.crs.to_wkt()}
        if self.regions:
            data["regions"] = [region.metadata() for region in self.regions]
        return data

    @classmethod
    def from_metadata(cls, data: dict) -> "Grid":
        regions = tuple(Region.from_metadata(region) for region in data.get("regions", ()))
        return cls(tuple(data["shape"]), Affine(*data["transform"]), CRS.from_wkt(data["crs"]), regions)

    def lonlat_to_xy(self, lon, lat):
        if not self.regions:
            return self._from_lonlat.transform(lon, lat, errcheck=True)
        scalar = np.ndim(lon) == 0 and np.ndim(lat) == 0
        lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
        lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))
        x = np.full(lon.shape, _OUTSIDE)
        y = np.full(lon.shape, _OUTSIDE)
        pending = np.ones(lon.shape, dtype=bool)
        for region, project in zip(self.regions, self._region_from_lonlat):
            index = np.flatnonzero(pending)
            if not index.size:
                break
            east, north = project.transform(lon[index], lat[index])
            with np.errstate(invalid="ignore"):
                col, row = ~region.transform * (np.asarray(east), np.asarray(north))
                height, width = region.shape
                inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
            found = index[inside]
            x[found], y[found] = self.transform * (col[inside], row[inside] + region.row_start)
            pending[found] = False
        return (float(x[0]), float(y[0])) if scalar else (x, y)

    def lonlat_to_rowcol(self, lon, lat):
        x, y = self.lonlat_to_xy(lon, lat)
        return rowcol(self.transform, x, y)

    def rowcol_to_lonlat(self, row, col):
        if not self.regions:
            x, y = xy(self.transform, row, col)
            return self._to_lonlat.transform(x, y, errcheck=True)
        scalar = np.ndim(row) == 0 and np.ndim(col) == 0
        row = np.atleast_1d(np.asarray(row))
        col = np.atleast_1d(np.asarray(col))
        lon = np.full(row.shape, np.nan)
        lat = np.full(row.shape, np.nan)
        for region, project in zip(self.regions, self._region_to_lonlat):
            height, width = region.shape
            local = row - region.row_start
            mine = (local >= 0) & (local < height) & (col >= 0) & (col < width)
            if mine.any():
                east, north = region.transform * (col[mine] + 0.5, local[mine] + 0.5)
                lon[mine], lat[mine] = project.transform(east, north, errcheck=True)
        return (float(lon[0]), float(lat[0])) if scalar else (lon, lat)

    def row_window(self, start: int, stop: int) -> "Grid":
        """Return the grid for a full-width slice of rows."""
        regions = tuple(replace(region, row_start=region.row_start - start) for region in self.regions)
        return replace(self, shape=(stop - start, self.shape[1]), regions=regions,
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


@dataclass(frozen=True)
class _Tile:
    path: Path
    crs: CRS
    res: tuple[float, float]
    lonlat: tuple[float, float, float, float]


def _tile_info(path: Path) -> _Tile:
    with rasterio.open(path) as source:
        if source.crs is None:
            raise ValueError(f"Layer file {path} has no CRS.")
        crs = CRS.from_user_input(source.crs)
        lonlat = transform_bounds(source.crs, 4326, *source.bounds, densify_pts=21)
        return _Tile(path, crs, source.res, tuple(lonlat))


def _touching(first: _Tile, second: _Tile) -> bool:
    return (first.lonlat[0] <= second.lonlat[2] + _TOUCH_DEGREES
            and second.lonlat[0] <= first.lonlat[2] + _TOUCH_DEGREES
            and first.lonlat[1] <= second.lonlat[3] + _TOUCH_DEGREES
            and second.lonlat[1] <= first.lonlat[3] + _TOUCH_DEGREES)


def _clusters(tiles: list[_Tile]) -> list[list[_Tile]]:
    """Group tiles into contiguous areas, in order of each area's first file."""
    parent = list(range(len(tiles)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first in range(len(tiles)):
        for second in range(first + 1, len(tiles)):
            if _touching(tiles[first], tiles[second]):
                parent[find(second)] = find(first)
    groups = {}
    for index, tile in enumerate(tiles):
        groups.setdefault(find(index), []).append(tile)
    return list(groups.values())


def _same_crs_groups(tiles: list[_Tile]) -> list[list[_Tile]]:
    groups = []
    for tile in tiles:
        for group in groups:
            if group[0].crs == tile.crs:
                group.append(tile)
                break
        else:
            groups.append([tile])
    return groups


def _lonlat_box(tiles: list[_Tile]) -> tuple[float, float, float, float]:
    return (min(tile.lonlat[0] for tile in tiles), min(tile.lonlat[1] for tile in tiles),
            max(tile.lonlat[2] for tile in tiles), max(tile.lonlat[3] for tile in tiles))


def _region_crs(tiles: list[_Tile], working_crs: str) -> CRS:
    source_crs = tiles[0].crs
    crs = source_crs
    if working_crs != "auto":
        crs = CRS.from_user_input(working_crs)
    elif source_crs.is_geographic or any(tile.crs != source_crs for tile in tiles):
        west, south, east, north = _lonlat_box(tiles)
        lon, lat = (west + east) / 2, (south + north) / 2
        zone = min(60, max(1, int((lon + 180) // 6) + 1))
        crs = CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)

    if not crs.is_projected or any(axis.unit_conversion_factor != 1 for axis in crs.axis_info):
        raise ValueError("Set grid.working_crs to a projected CRS with meter units.")
    return crs


def _region_grid(mosaics: list[Path], crs: CRS, resolution: float | None) -> tuple[tuple[int, int], Affine]:
    sources = []
    for path in mosaics:
        with rasterio.open(path) as reference:
            sources.append((reference.crs, reference.width, reference.height,
                            reference.bounds, reference.transform))
    candidates = []
    for source_crs, width, height, bounds, transform in sources:
        if CRS.from_user_input(source_crs) == crs and (
                resolution is None or (isclose(transform.a, resolution, rel_tol=1e-9)
                                       and isclose(-transform.e, resolution, rel_tol=1e-9))):
            candidates.append((transform, width, height))
        else:
            candidates.append(calculate_default_transform(
                source_crs, crs, width, height, *bounds, resolution=resolution))
    if len(candidates) == 1:
        transform, width, height = candidates[0]
        return (height, width), transform
    boxes = [array_bounds(height, width, transform) for transform, width, height in candidates]
    pixel = resolution or float(np.median([transform.a for transform, _, _ in candidates]))
    left, bottom = min(box[0] for box in boxes), min(box[1] for box in boxes)
    right, top = max(box[2] for box in boxes), max(box[3] for box in boxes)
    return ((ceil((top - bottom) / pixel), ceil((right - left) / pixel)),
            from_origin(left, top, pixel, pixel))


def _stack_regions(grids, crss, pixel: float, gap: int) -> Grid:
    regions = []
    row = 0
    for number, ((shape, transform), crs) in enumerate(zip(grids, crss), 1):
        regions.append(Region(f"region_{number:02d}", crs, transform, tuple(shape), row))
        row += shape[0] + gap
    width = max(region.shape[1] for region in regions)
    return Grid((row - gap, width), Affine(pixel, 0, 0, 0, -pixel, 0), regions[0].crs, tuple(regions))


def _gap_rows(config: dict, pixel: float) -> int:
    """Empty rows between regions so neighborhoods and point spacing never reach across them."""
    features, pool = config.get("features"), config.get("pool")
    radii = features.get("radii_m") if isinstance(features, dict) else None
    spacing = pool.get("min_point_spacing_m", 5000) if isinstance(pool, dict) else 5000
    values = [*(radii if isinstance(radii, list) else []), spacing]
    distance = max((float(value) for value in values
                    if type(value) in (int, float) and isfinite(value)), default=0.0)
    return ceil(distance / pixel) + _GAP_MARGIN_ROWS


def _align(source, transform: Affine, crs: CRS, kind: str, destination, first: bool = True) -> None:
    _, nodata, resampling = _FORMATS[kind]
    reproject(rasterio.band(source, 1), destination, src_nodata=nodata,
              dst_transform=transform, dst_crs=crs, dst_nodata=nodata,
              resampling=resampling, init_dest_nodata=first)


def _align_sources(sources: list[Path], transform: Affine, crs: CRS, kind: str, destination) -> None:
    for position, path in enumerate(sources):
        with rasterio.open(path) as source:
            _align(source, transform, crs, kind, destination, position == 0)
    if not sources:
        destination.fill(_FORMATS[kind][1])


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
        layer.valid_fraction = valid_counts[name] / grid.area_pixels
        layer.reference_coverage = covered_counts[name] / reference_count if reference_count else 0.0


@contextmanager
def load_layers(config: dict) -> Iterator[tuple[Grid, dict[str, AlignedLayer]]]:
    """Yield the common grid and aligned layers, releasing scratch files on exit.

    Reference tiles that touch form one region each. Regions far apart get their own
    meter grid and are stacked into a single grid so they share one pool and one model.
    """
    reference_name = config["grid"]["reference_layer"]
    working_crs = config["grid"].get("working_crs", "auto")
    with TemporaryDirectory(prefix="classifier-grid-") as temporary, ExitStack() as opened:
        scratch = Path(temporary)
        settings = config["layers"]
        tiles = {layer["name"]: [_tile_info(path) for path in _layer_files(layer["path"])]
                 for layer in settings}
        clusters = _clusters(tiles[reference_name])
        multiple = len(clusters) > 1
        boxes = [_lonlat_box(cluster) for cluster in clusters]

        def region_mosaics(index: int, number: int, chosen: list[_Tile]) -> list[Path]:
            layer = settings[index]
            return [_mosaic(tuple(tile.path for tile in group), scratch / f"{index}_{number}_{position}",
                            layer["kind"], layer.get("nodata"))
                    for position, group in enumerate(_same_crs_groups(chosen))]

        reference_index = next(index for index, layer in enumerate(settings)
                               if layer["name"] == reference_name)
        reference_mosaics = [region_mosaics(reference_index, number, cluster)
                             for number, cluster in enumerate(clusters)]
        crss = [_region_crs(cluster, working_crs) for cluster in clusters]
        resolution = None
        if multiple:
            resolution = float(np.median([_region_grid(mosaics, crs, None)[1].a
                                          for mosaics, crs in zip(reference_mosaics, crss)]))
        grids = [_region_grid(mosaics, crs, resolution) for mosaics, crs in zip(reference_mosaics, crss)]
        if multiple:
            grid = _stack_regions(grids, crss, resolution, _gap_rows(config, resolution))
        else:
            grid = Grid(grids[0][0], grids[0][1], crss[0])
        height, width = grid.shape
        use_disk = exceeds_memory_limit(grid, len(settings))

        aligned = {}
        for index, layer in enumerate(settings):
            name, kind = layer["name"], layer["kind"]
            dtype, nodata, _ = _FORMATS[kind]
            sources = []
            for number, box in enumerate(boxes):
                if name == reference_name:
                    sources.append(reference_mosaics[number])
                    continue
                chosen = tiles[name]
                if multiple:
                    west, south, east, north = box
                    margin = _MARGIN_DEGREES
                    chosen = [tile for tile in chosen
                              if tile.lonlat[0] <= east + margin and tile.lonlat[2] >= west - margin
                              and tile.lonlat[1] <= north + margin and tile.lonlat[3] >= south - margin]
                sources.append(region_mosaics(index, number, chosen))
            targets = ([(region.transform, region.crs, region.shape, region.row_start)
                        for region in grid.regions] if multiple
                       else [(grid.transform, grid.crs, grid.shape, 0)])

            if use_disk:
                path = scratch / f"aligned_{index}.tif"
                with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                                   count=1, dtype=dtype, nodata=nodata, crs=grid.crs,
                                   transform=grid.transform, tiled=True, BIGTIFF="IF_SAFER") as target:
                    if multiple:
                        for _, block in target.block_windows(1):
                            target.write(np.full((block.height, block.width), nodata, dtype=dtype),
                                         1, window=block)
                    for (transform, crs, shape, row), mosaics in zip(targets, sources):
                        if multiple:
                            values = np.empty(shape, dtype=dtype)
                            _align_sources(mosaics, transform, crs, kind, values)
                            target.write(values, 1, window=Window(0, row, shape[1], shape[0]))
                        else:
                            _align_sources(mosaics, transform, crs, kind, rasterio.band(target, 1))
                data = opened.enter_context(rasterio.open(path))
            else:
                data = np.full(grid.shape, nodata, dtype=dtype) if multiple else np.empty(grid.shape, dtype=dtype)
                for (transform, crs, shape, row), mosaics in zip(targets, sources):
                    if multiple:
                        values = np.empty(shape, dtype=dtype)
                        _align_sources(mosaics, transform, crs, kind, values)
                        data[row:row + shape[0], :shape[1]] = values
                    else:
                        _align_sources(mosaics, transform, crs, kind, data)
            for mosaics in sources:
                for mosaic in mosaics:
                    mosaic.unlink(missing_ok=True)

            names = sorted({tile.crs.to_string() for tile in tiles[name]})
            original_crs = names[0] if len(names) == 1 else f"{len(names)} different CRS"
            aligned[name] = AlignedLayer(kind, tuple(_layer_files(layer["path"])), original_crs,
                                         tiles[name][0].res, data)
        _measure_coverage(aligned, reference_name, grid)
        yield grid, aligned


def exceeds_memory_limit(grid: Grid, layer_count: int) -> bool:
    height, width = grid.shape
    return height * width * layer_count * 4 > _MEMORY_LIMIT_BYTES


def format_grid_summary(grid: Grid, layers: dict[str, AlignedLayer]) -> str:
    """Return original layer metadata and coverage for the interface to display."""
    dx, dy = grid.pixel_size_m
    height, width = grid.shape
    if grid.regions:
        lines = [f"Grid {width} x {height}, {len(grid.regions)} regions stacked, {dx:g} x {dy:g} m pixels"]
        lines.extend(f"  {region.name}: {region.crs.to_string()} | {region.shape[1]} x {region.shape[0]} pixels"
                     for region in grid.regions)
    else:
        lines = [f"Grid {width} x {height}, {grid.crs.to_string()}, {dx:g} x {dy:g} m pixels"]
    for name, layer in layers.items():
        original_dx, original_dy = layer.original_pixel_size
        lines.append(f"  {name} ({layer.kind}) | {layer.original_crs} | "
                     f"original pixels {original_dx:g} x {original_dy:g} | {layer.valid_fraction:.1%} valid")
        if layer.reference_coverage < 0.5:
            lines.append(f"  WARNING: {name} covers {layer.reference_coverage:.1%} of the valid reference area.")
    return "\n".join(lines)
