"""Export the model, validation results, and classified grid for a completed batch."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from sklearn.metrics import confusion_matrix
import yaml

from .categories import label_categories
from .grid import Grid
from .modeling import FittedModel, accepted_category
from .pool import valid_pixels
from .registry import Feature
from .stopping import StopResult


_WINDOW_PIXELS = 65_536


def _write_map(folder: Path, grid: Grid, features: dict[str, Feature], model: FittedModel) -> None:
    arrays = {name: (feature.kind, feature.read()) for name, feature in features.items()}
    height, width = grid.shape
    rows_per_window = max(1, _WINDOW_PIXELS // width)
    if grid.regions:
        targets = [(folder / f"classified_map_{region.name}.tif", region.crs, region.transform,
                    region.row_start, *region.shape) for region in grid.regions]
    else:
        targets = [(folder / "classified_map.tif", grid.crs, grid.transform, 0, height, width)]
    for path, crs, transform, top, rows, columns in targets:
        with rasterio.open(path, "w", driver="GTiff", height=rows, width=columns, count=1,
                           dtype="uint8", crs=crs, transform=transform, nodata=0,
                           compress="deflate", BIGTIFF="IF_SAFER") as raster:
            for start in range(top, top + rows, rows_per_window):
                stop = min(start + rows_per_window, top + rows)
                valid = valid_pixels(arrays, start, stop, width)
                codes = np.zeros(valid.shape, dtype="uint8")
                if valid.any():
                    inputs = pd.DataFrame({name: arrays[name][1][start:stop][valid]
                                           for name in model.feature_names},
                                          index=pd.RangeIndex(np.count_nonzero(valid)))
                    codes[valid] = model.predict(inputs) + 1
                raster.write(codes[:, :columns], 1, window=Window(0, start - top, columns, stop - start))


def _summary(config: dict, labels: pd.DataFrame, model: FittedModel,
             batch_id: int, stopping: StopResult) -> str:
    categories = config["categories"]
    records = labels.to_dict("records")
    counts = pd.Series([name for record in records for name in label_categories(record)]).value_counts()
    both = any(len(label_categories(record)) > 1 for record in records)
    lines = [f"Model batch: {batch_id}", f"Labels: {len(labels)}",
             "Labels per category" + (" (a label with two categories counts for both)" if both else "")]
    lines.extend(f"  {name}: {counts.get(name, 0)}" for name in categories["names"])
    lines.extend(("", "Cross-validated scores"))
    if model.scores:
        if categories["ordered"]:
            metrics = (("Mean absolute category error", "mean_absolute_category_error"),
                       ("Accuracy", "accuracy"))
        else:
            metrics = (("Accuracy", "accuracy"), ("Macro-F1", "macro_f1"))
        for role, (label, key) in zip(("Primary", "Secondary"), metrics):
            lines.append(f"  {role} metric ({label}): {model.scores[key]:.4f}")
        repeats = len(model.cv_predictions)
        lines.append(f"  Confusion matrix counts all {repeats * len(labels)} held-out predictions "
                     f"across {repeats} validation repeat(s). Rows are true categories.")
    else:
        lines.append("  Unavailable. The confusion matrix contains zero held-out predictions.")
    lines.append("")
    if stopping.agreement is None:
        lines.append("Recent agreement before labeling: Unavailable")
    else:
        lines.append(f"Recent agreement before labeling: {stopping.agreement:.1%} "
                     f"across {stopping.prediction_count} predictions")
    if stopping.agreement_within_one is not None:
        lines.append(f"Recent agreement within one category: {stopping.agreement_within_one:.1%}")
    lines.append(f"Stop verdict: {stopping.verdict}")
    lines.extend(("", "Model input features in order"))
    lines.extend(f"  {name}" for name in model.feature_names or ("None (constant prediction)",))
    lines.extend(("", "Raster category codes", "  0: nodata"))
    lines.extend(f"  {code}: {name}" for code, name in enumerate(categories["names"], 1))
    lines.extend(("", "Configuration", yaml.safe_dump(config, sort_keys=False, allow_unicode=True)))
    return "\n".join(lines)


def write_report(output_dir: Path, config: dict, grid: Grid, features: dict[str, Feature],
                 model: FittedModel, labels: pd.DataFrame, values: pd.DataFrame, *,
                 batch_id: int, stopping: StopResult) -> Path:
    """Write the six report files using the model's labeled points in training order."""
    names = config["categories"]["names"]
    if len(names) > np.iinfo(np.uint8).max:
        raise ValueError("A uint8 report map supports at most 255 categories.")
    codes = {name: index for index, name in enumerate(names)}
    targets = labels["category"].map(codes).to_numpy()
    second = labels["category_2"] if "category_2" in labels else pd.Series(np.nan, index=labels.index)
    alternates = second.map(codes).fillna(-1).astype(np.int64).to_numpy()
    held_out = model.cv_predictions
    if held_out is None:
        matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    else:
        actual = accepted_category(held_out.ravel(), np.tile(targets, len(held_out)),
                                   np.tile(alternates, len(held_out)), config["categories"]["ordered"])
        matrix = confusion_matrix(actual, held_out.ravel(), labels=np.arange(len(names)))
    predictions = model.predict(values)
    wrong = (predictions != targets) & (predictions != alternates)
    errors = labels.loc[wrong, ["point_id", "lat", "lon", "category", "evidence"]].copy()
    errors["category"] = ["; ".join(label_categories(record))
                          for record in labels.loc[wrong].to_dict("records")]
    errors["prediction"] = np.asarray(names)[predictions[wrong]]

    report = output_dir / "report"
    with TemporaryDirectory(prefix=".report-", dir=output_dir) as temporary:
        folder = Path(temporary)
        (folder / "rule.txt").write_text(model.rule + "\n", encoding="utf-8")
        (folder / "summary.txt").write_text(_summary(config, labels, model, batch_id, stopping),
                                           encoding="utf-8")
        pd.DataFrame(matrix, index=names, columns=names).to_csv(folder / "confusion_matrix.csv")
        errors.to_csv(folder / "misclassified.csv", index=False)
        joblib.dump(model, folder / "model_final.joblib", compress=3)
        _write_map(folder, grid, features, model)
        report.mkdir(exist_ok=True)
        for artifact in folder.iterdir():
            artifact.replace(report / artifact.name)
    return report
