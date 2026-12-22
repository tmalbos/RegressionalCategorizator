"""UI-independent project initialization and labeling session."""

from collections import Counter
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import chain
import json
from math import hypot, isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from pyproj.exceptions import ProjError
from rasterio.transform import rowcol
from scipy.spatial import cKDTree

from .categories import label_categories, parse_categories
from .evidence_loader import Evidence, load_evidence_hook
from .explain import explain
from .grid import Grid, format_grid_summary, load_config, load_layers
from .modeling import FittedModel, fit_model
from .pool import PoolRun, build_pool, load_prepared_pool, pool_settings
from .registry import FeatureRun, compute_features
from .report import write_report
from .selection import FeatureNeighbors, first_batch_groups, select_later_batch
from .stopping import StopResult, StoppingSettings, evaluate_stopping


_LABEL_COLUMNS = ("point_id", "lat", "lon", "evidence", "category", "category_index",
                  "category_2", "category_index_2",
                  "batch_id", "timestamp", "model_prediction_before_label")
_SECOND_CATEGORY_COLUMNS = ("category_2", "category_index_2")


@dataclass(frozen=True)
class ProjectInit:
    layer_summary: str
    feature_run: FeatureRun
    pool: PoolRun


def _output_dir(config: dict) -> Path:
    output = config.get("output_dir")
    if not isinstance(output, str) or not output.strip():
        raise ValueError("output_dir must name the directory for the run.")
    return Path(output)


@contextmanager
def _session_lock(output_dir: Path):
    """Serialize state changes and release the lock if the process exits."""
    with (output_dir / ".session.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"The run in {output_dir} is already in use.") from error
        yield


@contextmanager
def _atomic_write(path: Path):
    with TemporaryDirectory(prefix=".session-", dir=path.parent) as temporary:
        target = Path(temporary) / path.name
        with target.open("w", encoding="utf-8", newline="") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        target.replace(path)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_label_columns(features) -> None:
    collisions = set(_LABEL_COLUMNS).intersection(features)
    if collisions:
        raise ValueError(f"Feature names reserved for label columns: {', '.join(sorted(collisions))}.")


def init_project(config_path: str | Path) -> ProjectInit:
    """Validate the configuration, align layers, and prepare the candidate pool."""
    config = load_config(config_path)
    output = _output_dir(config)
    size, seed = pool_settings(config)
    output.mkdir(parents=True, exist_ok=True)
    with _session_lock(output):
        with load_layers(config) as (grid, layers):
            layer_summary = format_grid_summary(grid, layers)
            feature_run = compute_features(config_path, config, grid, layers)
        _validate_label_columns(feature_run.features)
        pool = build_pool(output, grid, feature_run.features, size, seed)
    return ProjectInit(layer_summary, feature_run, pool)


class Session:
    """Open an initialized run for labeling from any interface."""

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.config = load_config(self.config_path)
        self.output_dir = _output_dir(self.config)
        if not (self.output_dir / "pool_cache.json").is_file():
            raise ValueError(f"No saved pool in {self.output_dir}. Run init first.")
        self.category_names = tuple(self.config["categories"]["names"])
        _, self.seed = pool_settings(self.config)
        settings = self.config.get("session", {})
        if not isinstance(settings, dict):
            raise ValueError("Configure 'session' as a mapping.")
        self.batch_size = settings.get("batch_size", 5)
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("session.batch_size must be a positive integer.")
        self.random_points = settings.get("random_points_per_batch", 1)
        if type(self.random_points) is not int or not 0 <= self.random_points <= self.batch_size:
            raise ValueError("session.random_points_per_batch must be between 0 and session.batch_size.")
        self.first_batch_uses = settings.get("first_batch_uses", "base")
        if self.first_batch_uses not in ("base", "all"):
            raise ValueError("session.first_batch_uses must be 'base' or 'all'.")
        self.spacing = self.config["pool"].get("min_point_spacing_m", 5000)
        if type(self.spacing) not in (int, float) or not isfinite(self.spacing) or self.spacing < 0:
            raise ValueError("pool.min_point_spacing_m must be a nonnegative distance in meters.")
        self.stopping = StoppingSettings.from_config(self.config)
        self.ordered = self.config["categories"]["ordered"]

    def _batches(self) -> list[dict]:
        path = self.output_dir / "batches.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return []

    def _save_batches(self, batches: list[dict]) -> None:
        with _atomic_write(self.output_dir / "batches.json") as stream:
            json.dump(batches, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")

    def _labels(self) -> tuple[list[str], dict[str, dict]]:
        path = self.output_dir / "labels.csv"
        if not path.exists():
            return list(_LABEL_COLUMNS), {}
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            return reader.fieldnames, {label["point_id"]: label for label in reader}

    def _save_labels(self, columns: list[str], labels: dict[str, dict]) -> None:
        with _atomic_write(self.output_dir / "labels.csv") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(labels.values())

    def _save_status(self, statuses: pd.Series) -> None:
        with _atomic_write(self.output_dir / "point_status.csv") as stream:
            statuses.to_csv(stream)

    def _statuses(self, labels: dict[str, dict]) -> pd.Series:
        path = self.output_dir / "point_status.csv"
        statuses = pd.read_csv(path, dtype="str", index_col="point_id")["status"]
        # A label committed just before interruption takes precedence over its old status.
        to_recover = [key for key in labels if statuses.get(key) != "labeled"]
        for key in to_recover:
            statuses.loc[key] = "labeled"
        if to_recover:
            self._save_status(statuses)
        return statuses

    def _log(self, event: str) -> None:
        with (self.output_dir / "session_log.txt").open("a", encoding="utf-8") as stream:
            stream.write(f"{_timestamp()} {event}\n")

    @staticmethod
    def _pending(batch: dict, statuses: pd.Series) -> list[dict]:
        return [point for point in batch["points"]
                if statuses.get(point["point_id"]) not in ("labeled", "skipped")]

    def _new_batch(self, batch_id: int, statuses: pd.Series, labels: dict[str, dict],
                   model: FittedModel | None) -> list[dict]:
        prepared = load_prepared_pool(self.output_dir, self.config)
        points, grid, features = prepared
        _validate_label_columns(features)
        unseen = points[points["point_id"].map(statuses) == "unseen"]
        if unseen.empty:
            return []
        seed = self.seed + batch_id - 1
        hook = load_evidence_hook(self.config_path, self.config["evidence"], seed)
        arrays = {name: (feature.kind, feature.read()) for name, feature in features.items()}
        eligible = np.ones(len(unseen), dtype=bool)
        prior_locations = None
        neighbors = None
        if labels:
            frame = pd.DataFrame.from_dict(labels, orient="index")
            labeled, _, _ = self._training_features(frame, prepared)
            x, y = grid.lonlat_to_xy(frame["lon"].astype(float).to_numpy(),
                                     frame["lat"].astype(float).to_numpy())
            prior_locations = cKDTree(np.column_stack((x, y)))
            if self.spacing:
                xy = grid.transform * (unseen["col"].to_numpy() + 0.5,
                                       unseen["row"].to_numpy() + 0.5)
                distance, _ = prior_locations.query(np.column_stack(xy))
                eligible &= distance >= self.spacing
            if model is not None:
                neighbors = FeatureNeighbors(labeled, model.feature_names, features)
                eligible &= ~neighbors.contains(unseen)
        candidates = list(unseen[["point_id", "lat", "lon", "row", "col"]].itertuples(index=False, name=None))
        locations = []
        invalid = []
        batch = []

        def well_spaced(x: float, y: float) -> bool:
            return all(hypot(x - other_x, y - other_y) >= self.spacing
                       for other_x, other_y in locations)

        def accept(position: int) -> bool:
            if not eligible[position]:
                return False
            point_id, lat, lon, row, col = candidates[position]
            if not well_spaced(*(grid.transform * (col + 0.5, row + 0.5))):
                return False
            result = hook(float(lat), float(lon))
            actual = _evidence_pixel(result, grid)
            if actual is None:
                invalid.append(point_id)
                return False
            x, y, row, col = actual
            values = _feature_values(arrays, row, col)
            if values is None:
                invalid.append(point_id)
                return False
            if not well_spaced(x, y) or (prior_locations is not None and self.spacing
                                        and prior_locations.query([x, y])[0] < self.spacing):
                return False
            prediction = None
            if model is not None:
                actual_features = pd.DataFrame([values])
                if neighbors.contains(actual_features)[0]:
                    return False
                prediction = self.category_names[model.predict(actual_features)[0]]
            actual_lat, actual_lon, evidence = result
            locations.append((x, y))
            batch.append({"point_id": point_id, "lat": float(actual_lat),
                          "lon": float(actual_lon), "evidence": evidence,
                          "model_prediction_before_label": prediction, "features": values})
            return True

        if labels:
            select_later_batch(unseen, labeled, features, model, batch_size=self.batch_size,
                               random_points=self.random_points, seed=seed, batch_id=batch_id, accept=accept)
        else:
            groups = [iter(group) for group in first_batch_groups(
                unseen, features, batch_size=self.batch_size, uses=self.first_batch_uses, seed=seed)]
            for group in groups:
                any(accept(position) for position in group)
            # Reuse remaining candidates if a bin or cluster could not supply a point.
            remaining = chain.from_iterable(groups)
            while len(batch) < self.batch_size and any(accept(position) for position in remaining):
                pass

        if invalid:
            statuses.loc[invalid] = "invalid_evidence"
            self._save_status(statuses)
            self._log(f"Marked {len(invalid)} candidates as invalid evidence.")
        return batch

    def get_current_batch(self) -> list[dict]:
        """Return pending evidence items or create the next eligible batch."""
        with _session_lock(self.output_dir):
            batches = self._batches()
            _, labels = self._labels()
            statuses = self._statuses(labels)
            if batches and batches[-1]["state"] == "pending":
                items = self._pending(batches[-1], statuses)
            else:
                model = None
                if batches:
                    decision = self._refresh_stopping(batches, labels)
                    if decision.verdict != "CONTINUE":
                        return []
                    model = self._load_batch_model(batches[-1])
                batch_id = batches[-1]["id"] + 1 if batches else 1
                items = self._new_batch(batch_id, statuses, labels, model)
                if items:
                    batches.append({"id": batch_id, "state": "pending", "points": items})
                    self._save_batches(batches)
                    self._log(f"Created batch {batch_id} with {len(items)} points.")
            return [{key: item[key] for key in ("point_id", "lat", "lon", "evidence")} for item in items]

    def submit_label(self, point_id: str, category_or_skip: str | None) -> None:
        """Save one category, or two separated by ';', immediately. Pass None to skip the point."""
        if category_or_skip is not None:
            categories = parse_categories(category_or_skip, self.category_names)
        with _session_lock(self.output_dir):
            batches = self._batches()
            if not batches or batches[-1]["state"] != "pending":
                raise ValueError("There is no pending batch.")
            batch = batches[-1]
            columns, labels = self._labels()
            statuses = self._statuses(labels)
            point = next((item for item in self._pending(batch, statuses)
                          if item["point_id"] == point_id), None)
            if point is None:
                raise ValueError(f"Point {point_id!r} is not pending in batch {batch['id']}.")
            if category_or_skip is None:
                statuses.loc[point_id] = "skipped"
                self._save_status(statuses)
                self._log(f"Skipped point {point_id} in batch {batch['id']}.")
                return

            label = {key: point[key] for key in ("point_id", "lat", "lon", "evidence",
                                                "model_prediction_before_label")}
            label.update(self._category_fields(categories), batch_id=batch["id"], timestamp=_timestamp())
            label.update(point["features"])
            columns = list(dict.fromkeys([*columns, *_SECOND_CATEGORY_COLUMNS, *point["features"]]))
            labels[point_id] = label
            self._save_labels(columns, labels)
            statuses.loc[point_id] = "labeled"
            self._save_status(statuses)
            self._log(f"Labeled point {point_id} as {'; '.join(categories)!r} in batch {batch['id']}.")

    def _category_index(self, category: str) -> int:
        try:
            return self.category_names.index(category)
        except ValueError as error:
            raise ValueError(f"Unknown category {category!r}.") from error

    def _category_fields(self, categories: tuple[str, ...]) -> dict:
        indices = [self._category_index(category) for category in categories]
        second = len(categories) > 1
        return {"category": categories[0], "category_index": indices[0],
                "category_2": categories[1] if second else "",
                "category_index_2": indices[1] if second else ""}

    def _rules(self) -> list[dict]:
        return [{"name": rule["name"],
                 "rungs": {self._category_index(category): variable
                           for category, variable in rule["ladder"].items()}}
                for rule in self.config.get("rules", [])]

    def _alternates(self, frame: pd.DataFrame) -> list[int]:
        if "category_2" not in frame:
            return [-1] * len(frame)
        return [self._category_index(name) if isinstance(name, str) and name else -1
                for name in frame["category_2"]]

    def relabel(self, point_id: str, category: str) -> None:
        """Replace a label with one category, or two separated by ';'."""
        categories = parse_categories(category, self.category_names)
        with _session_lock(self.output_dir):
            columns, labels = self._labels()
            if point_id not in labels:
                raise ValueError(f"Point {point_id!r} has no saved label.")
            labels[point_id].update(self._category_fields(categories), timestamp=_timestamp())
            columns = list(dict.fromkeys([*columns, *_SECOND_CATEGORY_COLUMNS]))
            self._save_labels(columns, labels)
            self._log(f"Relabeled point {point_id} as {'; '.join(categories)!r}.")

    def _training_features(self, labels: pd.DataFrame, prepared=None):
        if prepared is None:
            prepared = load_prepared_pool(self.output_dir, self.config)
        _, grid, features = prepared
        values = labels.reindex(columns=list(features)).apply(pd.to_numeric, errors="coerce")
        missing = ~np.isfinite(values)
        for name, feature in features.items():
            if feature.kind == "categorical":
                missing[name] |= values[name] == -1
        needed = missing.columns[missing.any()]
        arrays = {name: features[name].read() for name in needed}
        for point_id in missing.index[missing.any(axis=1)]:
            # Earlier batches may predate a feature added by a later init.
            label = labels.loc[point_id]
            actual = _evidence_pixel((float(label["lat"]), float(label["lon"]), label["evidence"]), grid)
            if actual is None:
                continue
            _, _, row, col = actual
            for name in needed[missing.loc[point_id, needed]]:
                value = arrays[name][row, col].item()
                if np.isfinite(value) and (features[name].kind != "categorical" or value != -1):
                    values.at[point_id, name] = value
                    missing.at[point_id, name] = False
        unavailable = missing.columns[missing.any()]
        kinds = {name: feature.kind for name, feature in features.items() if name not in unavailable}
        for name, kind in kinds.items():
            if kind == "categorical":
                values[name] = values[name].astype("int32")
        return values, kinds, unavailable

    def _fit_batch(self, batch: dict, labels: dict[str, dict]) -> bool:
        """Refresh the batch model if its saved labels or feature cache changed."""
        training = {key: label for key, label in labels.items() if int(label["batch_id"]) <= batch["id"]}
        class_names = {layer["name"]: layer["class_names"] for layer in self.config["layers"]
                       if isinstance(layer.get("class_names"), dict)}
        pool = json.loads((self.output_dir / "pool_cache.json").read_text(encoding="utf-8"))
        key = sha256(json.dumps([self.category_names, self.ordered, self.seed, class_names,
                                 pool["key"], training, *([self._rules()] if self._rules() else [])]
                                ).encode("utf-8")).hexdigest()
        folder = self.output_dir / "models"
        model_path = folder / f"model_batch_{batch['id']}.joblib"
        rule_path = folder / f"rule_batch_{batch['id']}.txt"
        saved = batch.get("model", {})
        if saved.get("key") == key and (not training or (model_path.is_file() and rule_path.is_file())):
            return False

        model, notices = None, ()
        if training:
            frame = pd.DataFrame.from_dict(training, orient="index")
            features, kinds, unavailable = self._training_features(frame)
            targets = [self._category_index(category) for category in frame["category"]]
            model, notices = fit_model(features, targets, kinds, self.category_names, ordered=self.ordered,
                                       seed=self.seed, class_names=class_names,
                                       alternates=self._alternates(frame), rules=self._rules())
            if len(unavailable):
                notices += (f"Features missing at some labeled locations: {', '.join(unavailable)}.",)
        if model is not None:
            folder.mkdir(exist_ok=True)
            with TemporaryDirectory(prefix=".model-", dir=folder) as temporary:
                target = Path(temporary) / model_path.name
                joblib.dump(model, target, compress=3)
                target.replace(model_path)
            with _atomic_write(rule_path) as stream:
                stream.write(model.rule + "\n")
        batch["model"] = {"key": key, "rule": model.rule if model else None,
                          "scores": model.scores if model else None, "warnings": notices}
        return True

    def _load_batch_model(self, batch: dict) -> FittedModel | None:
        if batch["model"]["rule"] is None:
            return None
        return joblib.load(self.output_dir / "models" / f"model_batch_{batch['id']}.joblib")

    def _evaluate_stopping(self, completed: list[dict], labels: dict[str, dict]) -> StopResult:
        return evaluate_stopping(completed, labels, self.category_names, ordered=self.ordered,
                                 settings=self.stopping)

    def _refresh_stopping(self, batches: list[dict], labels: dict[str, dict]) -> StopResult:
        completed = [batch for batch in batches if batch["state"] == "completed"]
        latest = completed[-1]
        changed = self._fit_batch(latest, labels)
        completed_labels = {key: label for key, label in labels.items()
                            if int(label["batch_id"]) <= latest["id"]}
        decision = self._evaluate_stopping(completed, completed_labels)
        if changed or latest.get("stop_verdict") != decision.verdict:
            latest["stop_verdict"] = decision.verdict
            self._save_batches(batches)
        return decision

    def _misclassified(self, batch: dict, labels: dict[str, dict]) -> list[dict]:
        model = self._load_batch_model(batch)
        if model is None:
            return []
        frame = pd.DataFrame.from_dict({key: labels[key] for key in model.point_ids}, orient="index")
        values, _, _ = self._training_features(frame)
        errors = []
        for label, prediction in zip(frame.to_dict("records"), model.predict(values)):
            actual = [self._category_index(name) for name in label_categories(label)]
            if prediction not in actual:
                distance = min(abs(prediction - index) for index in actual) if self.ordered else 1
                errors.append((distance, {"point_id": label["point_id"], "evidence": label["evidence"],
                                          "category": "; ".join(label_categories(label)),
                                          "prediction": self.category_names[prediction]}))
        errors.sort(key=lambda item: item[0], reverse=True)
        return [label for _, label in errors[:10]]

    def get_status(self) -> dict:
        """Return the current counts, batch state, and latest completed batch's model."""
        with _session_lock(self.output_dir):
            batches = self._batches()
            _, labels = self._labels()
            completed = [batch for batch in batches if batch["state"] == "completed"]
            latest = completed[-1] if completed else None
            decision = self._refresh_stopping(batches, labels) if latest else None
            errors = self._misclassified(latest, labels) if decision and decision.verdict == "FAILING" else []
        counts = Counter(name for label in labels.values() for name in label_categories(label))
        active = batches[-1] if batches and batches[-1]["state"] == "pending" else None
        model = latest["model"] if latest else {}
        return {"label_count": len(labels),
                "labels_per_category": {name: counts[name] for name in self.category_names},
                "current_batch": active["id"] if active else None,
                "completed_batches": len(completed), "model_rule": model.get("rule"),
                "scores": model.get("scores"), "model_warnings": model.get("warnings", ()),
                "stop_verdict": decision.verdict if decision else None,
                "agreement": decision.agreement if decision else None,
                "agreement_within_one": decision.agreement_within_one if decision else None,
                "agreement_prediction_count": decision.prediction_count if decision else 0,
                "stop_reasons": list(decision.reasons) if decision else [],
                "misclassified": errors}

    def write_report(self) -> Path:
        """Export the latest completed batch's model and the data it was fitted on."""
        with _session_lock(self.output_dir):
            batches = self._batches()
            latest = next((batch for batch in reversed(batches) if batch["state"] == "completed"), None)
            if latest is None:
                raise ValueError("No completed batch to report. Complete a labeling batch first.")
            _, labels = self._labels()
            decision = self._refresh_stopping(batches, labels)
            model = self._load_batch_model(latest)
            if model is None:
                raise ValueError("No fitted model to report. Complete a batch with at least one label.")
            frame = pd.DataFrame.from_dict({key: labels[key] for key in model.point_ids}, orient="index")
            prepared = load_prepared_pool(self.output_dir, self.config)
            _, grid, features = prepared
            values, _, _ = self._training_features(frame, prepared)
            return write_report(self.output_dir, self.config, grid, features, model, frame, values,
                                batch_id=latest["id"], stopping=decision)

    def explain(self) -> str:
        """Refit the latest completed batch's labels and describe everything the model search did."""
        with _session_lock(self.output_dir):
            batches = self._batches()
            latest = next((batch for batch in reversed(batches) if batch["state"] == "completed"), None)
            if latest is None:
                raise ValueError("No completed batch to explain. Complete a labeling batch first.")
            _, labels = self._labels()
            training = {key: label for key, label in labels.items() if int(label["batch_id"]) <= latest["id"]}
            if not training:
                raise ValueError("No labels to explain yet.")
            class_names = {layer["name"]: layer["class_names"] for layer in self.config["layers"]
                           if isinstance(layer.get("class_names"), dict)}
            frame = pd.DataFrame.from_dict(training, orient="index")
            values, kinds, unavailable = self._training_features(frame)
            targets = [self._category_index(category) for category in frame["category"]]
            trace = []
            model, _ = fit_model(values, targets, kinds, self.category_names, ordered=self.ordered,
                                 seed=self.seed, class_names=class_names,
                                 alternates=self._alternates(frame), trace=trace, rules=self._rules())
            return explain(self.output_dir, self.category_names, self.ordered, frame, values, kinds,
                           unavailable, model, trace, latest["id"])

    def finish_batch(self) -> str | None:
        """Close an answered batch and return its stopping verdict."""
        with _session_lock(self.output_dir):
            batches = self._batches()
            if not batches or batches[-1]["state"] == "completed":
                return None
            batch = batches[-1]
            _, labels = self._labels()
            if self._pending(batch, self._statuses(labels)):
                raise ValueError(f"Batch {batch['id']} still has unanswered points.")
            self._fit_batch(batch, labels)
            batch["state"] = "completed"
            decision = self._evaluate_stopping(batches, labels)
            batch["stop_verdict"] = decision.verdict
            self._save_batches(batches)
            self._log(f"Completed batch {batch['id']}. Verdict: {decision.verdict}.")
        return decision.verdict


def _evidence_pixel(result: Evidence | None, grid: Grid) -> tuple[float, float, int, int] | None:
    if result is None:
        return None
    lat, lon, evidence = result
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("The evidence hook must return a nonempty evidence string or None.")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    try:
        x, y = grid.lonlat_to_xy(lon, lat)
    except ProjError:
        return None
    row, col = rowcol(grid.transform, x, y)
    height, width = grid.shape
    if 0 <= row < height and 0 <= col < width:
        return x, y, row, col
    return None


def _feature_values(arrays, row: int, col: int) -> dict[str, int | float] | None:
    values = {}
    for name, (kind, array) in arrays.items():
        value = array[row, col].item()
        valid = np.isfinite(value) if kind == "continuous" else value != -1
        if not valid:
            return None
        values[name] = value
    return values
