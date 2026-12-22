"""Select diverse initial points and informative later points."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .modeling import FittedModel
from .registry import Feature


def first_batch_groups(points: pd.DataFrame, features: dict[str, Feature], *,
                       batch_size: int, uses: str, seed: int) -> list[np.ndarray]:
    """Return candidate positions in preference order within each bin or cluster."""
    if points.empty:
        return []
    selected = [feature for feature in features.values() if uses == "all" or feature.is_base]
    continuous = [feature.name for feature in selected if feature.kind == "continuous"]
    categorical = [feature.name for feature in selected if feature.kind == "categorical"]
    columns = []
    if continuous:
        columns.append(StandardScaler().fit_transform(points[continuous]))
    for name in categorical:
        columns.append(pd.get_dummies(points[name], dtype=np.float64).to_numpy())
    space = np.column_stack(columns)
    count = min(batch_size, len(space))
    if space.shape[1] == 1:
        random = np.random.default_rng(seed)
        groups = np.array_split(np.argsort(space[:, 0], kind="stable"), count)
        return [random.permutation(group) for group in groups]

    count = min(count, len(np.unique(space, axis=0)))
    model = KMeans(n_clusters=count, random_state=seed % 2**32, n_init=10).fit(space)
    groups = []
    for cluster, center in enumerate(model.cluster_centers_):
        members = np.flatnonzero(model.labels_ == cluster)
        distances = np.linalg.norm(space[members] - center, axis=1)
        groups.append(members[np.argsort(distances, kind="stable")])
    return groups


class FeatureNeighbors:
    """Find near-duplicates using scaled continuous values and exact class codes."""

    def __init__(self, labeled: pd.DataFrame, names: tuple[str, ...], features: dict[str, Feature]):
        self.names = list(names)
        values = labeled[self.names].dropna().to_numpy(dtype=float)
        self.tree = None
        if self.names and len(values):
            self.center = values[0]
            self.scale = np.ones(len(names))
            continuous = [i for i, name in enumerate(names) if features[name].kind == "continuous"]
            std = values[:, continuous].std(axis=0)
            self.scale[continuous] = np.where(std > 0, std, 1)
            self.tree = cKDTree((values - self.center) / self.scale)

    def contains(self, points: pd.DataFrame) -> np.ndarray:
        if self.tree is None:
            return np.zeros(len(points), dtype=bool)
        values = points[self.names].to_numpy(dtype=float)
        distance, _ = self.tree.query((values - self.center) / self.scale, p=np.inf)
        return distance <= 0.05


def _tree_distances(model: FittedModel, points: pd.DataFrame):
    estimator = model.pipeline.named_steps["estimator"]
    distances = np.full(len(points), np.inf)
    nearest = np.full(len(points), -1, dtype=int)
    sides = np.zeros(len(points), dtype=bool)
    boundary = getattr(estimator, "boundary_distances", None)
    if boundary is not None and not points.empty:
        return boundary(points.loc[:, list(model.feature_names)])
    if not isinstance(estimator, DecisionTreeClassifier) or points.empty:
        return distances, nearest, sides

    tree = estimator.tree_
    preprocess = model.pipeline.named_steps["features"]
    columns = preprocess.output_indices_["continuous"]
    splits = np.flatnonzero(tree.feature >= 0)
    continuous = splits[(tree.feature[splits] >= columns.start) & (tree.feature[splits] < columns.stop)]
    if not len(continuous):
        return distances, nearest, sides
    transformed = preprocess.transform(points.loc[:, list(model.feature_names)]).astype(np.float32)
    # In mixed trees, a categorical-only path has no continuous threshold to approach.
    paths = estimator.decision_path(transformed).tocsc() if len(continuous) < len(splits) else None
    for node in continuous:
        if paths is None:
            rows = slice(None)
        else:
            rows = paths.indices[paths.indptr[node]:paths.indptr[node + 1]]
        delta = transformed[rows, tree.feature[node]].astype(float) - tree.threshold[node]
        distance = np.abs(delta)
        closer = distance < distances[rows]
        positions = np.flatnonzero(closer) if paths is None else rows[closer]
        distances[positions] = distance[closer]
        nearest[positions] = node
        sides[positions] = delta[closer] > 0
    return distances, nearest, sides


def _uncertainty_order(points, labeled, model, random):
    if model is None:
        return random.permutation(len(points)), []
    distance, nearest, sides = _tree_distances(model, points)
    threshold = np.flatnonzero(nearest >= 0)
    others = np.flatnonzero(nearest < 0)
    ties = random.random(len(points))
    threshold = threshold[np.lexsort((ties[threshold], distance[threshold]))]
    if len(others):
        probabilities = np.sort(model.predict_proba(points.iloc[others]), axis=1)
        margin = probabilities[:, -1].copy()
        if probabilities.shape[1] > 1:
            margin -= probabilities[:, -2]
        others = others[np.lexsort((ties[others], margin))]

    ranks = np.empty(len(points))
    for ordered in (threshold, others):
        if len(ordered):
            ranks[ordered] = np.arange(len(ordered)) / len(ordered)
    order = np.lexsort((ties, ranks))

    _, labeled_nearest, _ = _tree_distances(model, labeled.dropna(subset=list(model.feature_names)))
    coverage = pd.Series(labeled_nearest).value_counts()
    groups = []
    for node in sorted(np.unique(nearest[threshold]), key=lambda node: coverage.get(node, 0)):
        group = threshold[nearest[threshold] == node]
        groups.append((iter(group[~sides[group]]), iter(group[sides[group]])))
    return order, groups


def select_later_batch(points: pd.DataFrame, labeled: pd.DataFrame, features: dict[str, Feature],
                       model: FittedModel | None, *, batch_size: int, random_points: int,
                       seed: int, batch_id: int, accept: Callable[[int], bool]) -> None:
    """Offer ranked positions until accept has filled the batch or the pool is exhausted."""
    if points.empty:
        return
    random = np.random.default_rng(seed)
    order, boundaries = _uncertainty_order(points, labeled, model, random)
    exploration = random.permutation(len(points))
    categorical_base = next((name for name, feature in features.items()
                             if feature.is_base and feature.kind == "categorical"), None)
    if categorical_base is not None:
        counts = labeled[categorical_base].value_counts()
        rarity = points[categorical_base].iloc[exploration].map(counts).fillna(0)
        exploration = exploration[np.argsort(rarity.to_numpy(), kind="stable")]

    tried = np.zeros(len(points), dtype=bool)

    def take(positions):
        for position in positions:
            if not tried[position]:
                tried[position] = True
                if accept(position):
                    return True
        return False

    remaining = batch_size
    exploration = iter(exploration)
    for _ in range(random_points):
        if not take(exploration):
            return
        remaining -= 1

    # Give each split one turn and alternate the starting side across batches.
    for low, high in boundaries:
        if not remaining:
            return
        preferred, opposite = (low, high) if batch_id % 2 == 0 else (high, low)
        if take(preferred) or take(opposite):
            remaining -= 1

    fallback = iter(order)
    for _ in range(remaining):
        if not take(fallback):
            break
