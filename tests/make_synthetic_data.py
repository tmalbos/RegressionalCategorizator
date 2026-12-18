"""Generate both synthetic domain packs' input rasters and category maps."""

from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import Affine, from_origin
from rasterio.warp import transform_bounds


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "runs" / "synthetic"
PROJECTED_CRS = "EPSG:32631"
CONTINUOUS_NODATA = -9999.0


def _write(path, values, transform, crs, nodata):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = values.shape
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                       count=1, dtype=values.dtype, transform=transform, crs=crs,
                       nodata=nodata, compress="deflate", tiled=True) as dataset:
        dataset.write(values, 1)


def make_relief(folder: Path) -> None:
    size = 2000
    row, col = np.ogrid[:size, :size]
    zone = (row // 400 + 2 * (col // 400)) % 5
    amplitude = np.array([0.35, 3.5, 14, 45, 150], dtype=np.float32)
    waves = np.sin(2 * np.pi * col / 22) + 0.6 * np.sin(2 * np.pi * (row + col) / 34)
    tilt = 500 + 0.14 * col + 0.08 * row
    values = (tilt + amplitude[zone] * waves).astype(np.float32)
    truth = (zone + 1).astype(np.uint8)
    values[120:160, 200:270] = CONTINUOUS_NODATA
    truth[120:160, 200:270] = 0

    transform = from_origin(500_000, 4_660_000, 30, 30)
    half = size // 2
    for top in (0, half):
        for left in (0, half):
            tile = values[top:top + half, left:left + half]
            tile_transform = transform * Affine.translation(left, top)
            _write(folder / "tiles" / f"tile_{top}_{left}.tif", tile, tile_transform,
                   PROJECTED_CRS, CONTINUOUS_NODATA)
    _write(folder / "truth.tif", truth, transform, PROJECTED_CRS, 0)


def _pixel_centers(size, resolution):
    return (np.arange(size) + 0.5) * resolution


def _substrate(easting, southing):
    band = (southing // 4500).astype(int)
    other = np.array([1, 3, 4])[(easting // 6000 + band // 2).astype(int) % 3]
    return np.where(band % 2 == 0, 2, other).astype(np.int16)


def make_toy_nominal(folder: Path) -> None:
    # Leave enough room to keep sampling with the configured 5 km spacing.
    left, top, extent = 470_000, 4_650_000, 60_000
    transform = from_origin(left, top, 60, 60)
    offsets = _pixel_centers(extent // 60, 60)
    easting, southing = offsets[None, :], offsets[:, None]
    wetness = np.sin(easting / 4900) + 0.3 * np.cos(southing / 3500)
    moisture = (0.5 + 0.35 * np.tanh(4 * wetness)).astype(np.float32)
    substrate_at_reference = _substrate(easting, southing)
    # A and B are the wetter categories. Only A and C have substrate class 2.
    truth = (1 + 2 * (moisture < 0.5) + (substrate_at_reference != 2)).astype(np.uint8)
    moisture[80:100, 60:95] = CONTINUOUS_NODATA
    truth[80:100, 60:95] = 0
    _write(folder / "moisture.tif", moisture, transform, PROJECTED_CRS, CONTINUOUS_NODATA)

    substrate_offsets = _pixel_centers(extent // 30, 30)
    substrate = _substrate(substrate_offsets[None, :], substrate_offsets[:, None])
    substrate[800:840, 900:930] = 255
    truth[substrate[1::2, 1::2] == 255] = 0
    _write(folder / "substrate.tif", substrate, from_origin(left, top, 30, 30), PROJECTED_CRS, 255)
    _write(folder / "truth.tif", truth, transform, PROJECTED_CRS, 0)

    warmth_crs = "EPSG:3857"
    west, south, east, north = transform_bounds(PROJECTED_CRS, warmth_crs,
                                               left - 300, top - extent - 300,
                                               left + extent + 300, top + 300)
    resolution = 100
    width = int(np.ceil((east - west) / resolution))
    height = int(np.ceil((north - south) / resolution))
    x, y = np.meshgrid(west + _pixel_centers(width, resolution), north - _pixel_centers(height, resolution))
    world_x, world_y = Transformer.from_crs(warmth_crs, PROJECTED_CRS, always_xy=True).transform(x, y)
    warmth = (16 + 4 * np.cos((world_y - top) / 4700) + 3 * np.sin((world_x - left) / 6200)).astype(np.float32)
    _write(folder / "warmth.tif", warmth, from_origin(west, north, resolution, resolution),
           warmth_crs, CONTINUOUS_NODATA)


def main() -> None:
    make_relief(OUTPUT_DIR / "relief")
    make_toy_nominal(OUTPUT_DIR / "toy_nominal")
    print(f"Synthetic GeoTIFFs written under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
