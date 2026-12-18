"""Label coordinates using a synthetic category raster."""

from collections.abc import Callable
from pathlib import Path
from random import Random

from pyproj import Transformer
import rasterio
from rasterio.transform import rowcol


def simulated_user(truth_path: Path, categories: list[str] | tuple[str, ...],
                   seed: int = 42) -> Callable[[float, float], str | None]:
    """Return a labeler with 5% label noise and None for pixels without truth."""
    with rasterio.open(truth_path) as truth:
        values = truth.read(1)
        transform = truth.transform
        project = Transformer.from_crs(4326, truth.crs, always_xy=True)
    random = Random(seed)

    def category_at(lat: float, lon: float) -> str | None:
        row, col = rowcol(transform, *project.transform(lon, lat))
        if not (0 <= row < values.shape[0] and 0 <= col < values.shape[1]):
            return None
        index = int(values[row, col]) - 1
        if not 0 <= index < len(categories):
            return None
        if random.random() < 0.05:
            return random.choice([name for number, name in enumerate(categories) if number != index])
        return categories[index]

    return category_at
