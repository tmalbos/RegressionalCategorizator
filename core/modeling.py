"""Search, score, and describe models for a configured category set."""

from dataclasses import dataclass
from inspect import signature
from itertools import combinations
import re
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import qr
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import LeaveOneOut, RepeatedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.tools.sm_exceptions import ConvergenceWarning


_LADDER_PASSES = 4


@dataclass(frozen=True)
class FittedModel:
    pipeline: Pipeline
    feature_names: tuple[str, ...]
    level: int
    rule: str
    scores: dict[str, float]
    point_ids: tuple[str, ...]
    cv_predictions: np.ndarray | None  # One row per repeat, in point_ids order.

    def predict(self, points: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(points.loc[:, list(self.feature_names)])

    def predict_proba(self, points: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(points.loc[:, list(self.feature_names)])


class _OrdinalFitError(ValueError):
    pass


class _OrdinalLogistic(ClassifierMixin, BaseEstimator):
    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes_, counts = np.unique(y, return_counts=True)
        self.class_prior_ = counts / counts.sum()
        # Centering for the rank check also detects columns that encode an intercept.
        centered = X - X.mean(axis=0)
        _, r, order = qr(centered, mode="economic", pivoting=True)
        diagonal = np.abs(np.diag(r))
        tolerance = max(X.shape) * np.finfo(float).eps * max(diagonal.max(initial=0), np.sqrt(len(X)))
        self.columns_ = np.sort(order[:np.count_nonzero(diagonal > tolerance)])
        if self.columns_.size:
            self.model_ = OrderedModel(y, X[:, self.columns_], distr="logit")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                result = self.model_.fit(method="bfgs", disp=False, maxiter=300, skip_hessian=True)
            self.params_ = np.asarray(result.params)
            if not result.mle_retvals["converged"] or not np.isfinite(self.params_).all():
                raise _OrdinalFitError("Ordinal logistic optimization did not converge.")
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.columns_.size:
            return np.tile(self.class_prior_, (len(X), 1))
        return self.model_.predict(self.params_, exog=X[:, self.columns_])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class _Ladder(ClassifierMixin, BaseEstimator):
    """The person's own rule: tests checked from the highest category down, first pass wins.

    rungs is ((category_index, variable), ...). Each step reads "variable > cutoff" for its
    category and anything that passes no test gets the lowest category. Only the cutoffs are
    fitted, to match as many labels as possible.
    """

    def __init__(self, rungs=()):
        self.rungs = rungs

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        wanted = dict(self.rungs)
        self.step_classes_ = self.classes_[1:]
        self.variables_ = tuple(wanted.get(category) for category in self.step_classes_)
        target = np.searchsorted(self.classes_, y)
        data = {name: np.asarray(X[name], dtype=float) for name in set(self.variables_) if name}
        cutoffs = [float(np.median(data[name])) if name else np.inf for name in self.variables_]
        for _ in range(_LADDER_PASSES):
            before = list(cutoffs)
            for step in reversed(range(len(cutoffs))):
                if self.variables_[step]:
                    cutoffs[step] = self._best_cutoff(data, target, cutoffs, step)
            if cutoffs == before:
                break
        self.cutoffs_ = tuple(cutoffs)
        self.used_ = tuple(dict.fromkeys(name for name in self.variables_ if name))
        spread = {name: data[name].std() for name in self.used_}
        self.spread_ = {name: float(value) if value > 0 else 1.0 for name, value in spread.items()}
        return self

    def _positions(self, data, cutoffs) -> np.ndarray:
        top = np.full(len(next(iter(data.values()))), -1)
        for step, name in enumerate(self.variables_):
            if name:
                top = np.where(data[name] > cutoffs[step], np.maximum(top, step), top)
        return top + 1

    def _best_cutoff(self, data, target, cutoffs, step) -> float:
        name = self.variables_[step]
        values = np.unique(data[name])
        options = (np.r_[values[0] - 1, (values[1:] + values[:-1]) / 2, values[-1] + 1]
                   if len(values) > 1 else np.array([values[0] - 1, values[0] + 1]))
        # On the same variable a lower category must not need a higher cutoff than a higher one.
        low, high = -np.inf, np.inf
        for other, other_name in enumerate(self.variables_):
            if other != step and other_name == name:
                if other < step:
                    low = max(low, cutoffs[other])
                else:
                    high = min(high, cutoffs[other])
        options = options[(options >= low) & (options <= high)]
        if not len(options):
            return cutoffs[step]
        others = list(cutoffs)
        others[step] = np.inf
        base = self._positions(data, others) - 1
        passed = data[name][:, None] > options[None, :]
        positions = np.where(passed, np.maximum(base[:, None], step), base[:, None]) + 1
        scores = (positions == target[:, None]).sum(axis=0)
        return float(np.median(options[scores == scores.max()]))

    def predict(self, X) -> np.ndarray:
        data = {name: np.asarray(X[name], dtype=float) for name in self.used_}
        return self.classes_[self._positions(data, self.cutoffs_)]

    def predict_proba(self, X) -> np.ndarray:
        return (self.predict(X)[:, None] == self.classes_[None, :]).astype(float)

    def boundary_distances(self, X):
        """Distance to the nearest cutoff (in spreads of its variable), which step, and the side."""
        distance = np.full(len(X), np.inf)
        nearest = np.full(len(X), -1, dtype=int)
        side = np.zeros(len(X), dtype=bool)
        for step, name in enumerate(self.variables_):
            if not name:
                continue
            delta = (np.asarray(X[name], dtype=float) - self.cutoffs_[step]) / self.spread_[name]
            closer = np.abs(delta) < distance
            distance[closer], nearest[closer], side[closer] = np.abs(delta)[closer], step, delta[closer] > 0
        return distance, nearest, side

    def describe(self, category_names: tuple[str, ...]) -> str:
        lines = ["Ladder rule. Check from the top; the first test that passes decides."]
        for step in reversed(range(len(self.variables_))):
            if self.variables_[step]:
                keyword = "elif" if len(lines) > 1 else "if"
                lines.append(f"  {keyword} {self.variables_[step]} > {self.cutoffs_[step]:.6g}: "
                             f"{category_names[self.step_classes_[step]]}")
        lines.append(f"  else: {category_names[self.classes_[0]]}")
        return "\n".join(lines)


@dataclass(frozen=True)
class _Candidate:
    level: int
    names: tuple[str, ...]
    estimator: BaseEstimator
    label: str = ""

    def pipeline(self, kinds: dict[str, str]) -> Pipeline:
        if not self.names or isinstance(self.estimator, _Ladder):
            return Pipeline([("estimator", self.estimator)])
        continuous = [name for name in self.names if kinds[name] == "continuous"]
        categorical = [name for name in self.names if kinds[name] == "categorical"]
        preprocess = ColumnTransformer([
            ("continuous", StandardScaler(), continuous),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ], sparse_threshold=0)
        return Pipeline([("features", preprocess), ("estimator", self.estimator)])


def _validation_splits(target: np.ndarray, counts: np.ndarray, seed: int):
    if len(target) < 30:
        return list(LeaveOneOut().split(target))
    folds = max(2, min(5, int(counts.min())))
    if counts.max() < folds:
        return list(RepeatedKFold(n_splits=folds, random_state=seed).split(target))
    with warnings.catch_warnings():
        # A singleton cannot appear in both training folds. Keep its held-out test.
        warnings.filterwarnings("ignore", message="The least populated class in y has only.*",
                                category=UserWarning)
        return list(RepeatedStratifiedKFold(n_splits=folds, random_state=seed).split(target, target))


def accepted_category(predicted, target, alternate, ordered: bool):
    """Return the labeled category that a prediction should be compared with.

    A prediction that matches either category of a two-category label counts as right.
    A wrong one is compared with the nearer category when ordered, else with the first.
    """
    if ordered:
        closer = (alternate >= 0) & (np.abs(predicted - alternate) < np.abs(predicted - target))
    else:
        closer = predicted == alternate
    return np.where(closer, alternate, target)


def _evaluate(candidate, points, target, alternate, kinds, splits, classes, ordered):
    if not splits:
        return {}, None
    data = points.loc[:, list(candidate.names)]
    pipeline = candidate.pipeline(kinds)
    predictions = []
    repeat = np.empty_like(target)
    tested = 0
    for train, test in splits:
        extra = train[alternate[train] >= 0]
        rows = np.concatenate([train, extra])
        labels = np.concatenate([target[train], alternate[extra]])
        if np.all(labels == labels[0]):
            repeat[test] = labels[0]
        else:
            fitted = clone(pipeline).fit(data.iloc[rows], labels)
            repeat[test] = fitted.predict(data.iloc[test])
        tested += len(test)
        if tested == len(target):
            predictions.append(repeat.copy())
            tested = 0
    predictions = np.stack(predictions)
    predicted = predictions.ravel()
    actual = accepted_category(predicted, np.tile(target, len(predictions)),
                               np.tile(alternate, len(predictions)), ordered)
    scores = {"accuracy": float(accuracy_score(actual, predicted))}
    if ordered:
        scores["mean_absolute_category_error"] = float(mean_absolute_error(actual, predicted))
    else:
        scores["macro_f1"] = float(f1_score(actual, predicted, labels=classes,
                                            average="macro", zero_division=0))
    return scores, predictions


def _l1_logistic(seed: int) -> LogisticRegression:
    options = {"solver": "saga", "l1_ratio": 1.0, "max_iter": 5000, "random_state": seed}
    penalty = signature(LogisticRegression).parameters.get("penalty")
    if penalty is not None and penalty.default != "deprecated":
        options["penalty"] = "l1"
    return LogisticRegression(**options)


def selection_tolerance(ordered: bool, label_count: int) -> float:
    """How much worse than the best score a simpler recipe may be and still be chosen."""
    return 0.05 if ordered else 1 / label_count


def describe_recipe(estimator) -> str:
    if isinstance(estimator, DummyClassifier):
        return "always the most common category"
    if isinstance(estimator, DecisionTreeClassifier):
        if estimator.max_depth is None:
            return f"decision tree (at most {estimator.max_leaf_nodes} outcomes)"
        return f"decision tree (depth {estimator.max_depth})"
    if isinstance(estimator, _Ladder):
        return "ladder of tests"
    if isinstance(estimator, _OrdinalLogistic):
        return "points formula (ordered categories)"
    if isinstance(estimator, LogisticRegression):
        return ("points formula (ignores weak variables)" if estimator.solver == "saga"
                else "points formula")
    if isinstance(estimator, RandomForestClassifier):
        return "forest of 200 trees voting (no readable rule)"
    return "boosted trees (no readable rule)"


def fit_model(points: pd.DataFrame, target, feature_kinds: dict[str, str],
              category_names: tuple[str, ...], *, ordered: bool, seed: int,
              class_names: dict | None = None, alternates=None, trace: list | None = None,
              rules: list[dict] | None = None) -> tuple[FittedModel | None, tuple[str, ...]]:
    """Use stored label features and category indices in corresponding row order.

    alternates holds each point's second category index, or -1 for none. Both categories
    are equally valid: the point teaches the model both, and a prediction matching either
    counts as right in the validation scores.

    rules holds the person's own ladders, each {"name": str, "rungs": {category_index: variable}}.
    Their variables are fixed and only the cutoffs are tuned, so they compete on the same
    validation as every other recipe and win ties.

    When trace is a list, one dict per recipe tried is appended to it: its level, variables,
    recipe, scores, whether it was within the tolerance of the best, and whether it was chosen.
    """
    target = np.asarray(target, dtype=np.int64)
    if target.ndim != 1 or len(target) != len(points) or np.any(
        (target < 0) | (target >= len(category_names))
    ):
        raise ValueError("Expected one configured category index per labeled point.")
    alternate = (np.full(len(target), -1, dtype=np.int64) if alternates is None
                 else np.asarray(alternates, dtype=np.int64))
    if alternate.shape != target.shape or np.any(
        (alternate < -1) | (alternate >= len(category_names)) | (alternate == target)
    ):
        raise ValueError("Expected each second category to be -1 or a different configured category index.")
    if not len(target):
        return None, ()
    seed %= 2**32
    classes, counts = np.unique(target, return_counts=True)
    trained = np.concatenate([target, alternate[alternate >= 0]])
    trained_classes, trained_counts = np.unique(trained, return_counts=True)
    missing = [name for index, name in enumerate(category_names) if index not in trained_classes]
    notices = []
    if len(target) < 15:
        notices.append("Fewer than 15 labels. Treat these scores and the fitted rule as provisional.")
    if missing:
        notices.append(f"Categories without labels: {', '.join(missing)}.")
    if len(target) >= 30 and trained_counts.min() == 1:
        notices.append("A category has only one label and is absent from some training folds.")

    names = tuple(name for name in feature_kinds if points[name].nunique() > 1)
    splits = _validation_splits(target, counts, seed) if len(target) > 1 else []
    evaluated = []
    unfitted = []
    ordinal_failed = False

    def loss(scores):
        if ordered:
            return scores["mean_absolute_category_error"]
        return 1 - scores["accuracy"]

    def evaluate(candidate):
        nonlocal ordinal_failed
        try:
            scores, predictions = _evaluate(candidate, points, target, alternate, feature_kinds,
                                            splits, trained_classes, ordered)
        except _OrdinalFitError:
            ordinal_failed = True
            unfitted.append(candidate)
            return
        evaluated.append((loss(scores) if scores else 0, candidate, scores, predictions))

    if len(trained_classes) == 1 or not names:
        evaluate(_Candidate(1, (), DummyClassifier(strategy="most_frequent")))
    else:
        for name in names:
            evaluate(_Candidate(1, (name,), DecisionTreeClassifier(
                max_leaf_nodes=len(trained_classes), random_state=seed)))
        top = [candidate.names[0] for _, candidate, _, _ in sorted(evaluated, key=lambda item: item[0])[:5]]
        for pair in combinations(top, 2):
            evaluate(_Candidate(2, pair, DecisionTreeClassifier(max_depth=3, random_state=seed)))
            logistic = _OrdinalLogistic() if ordered else LogisticRegression(solver="lbfgs", max_iter=1000)
            evaluate(_Candidate(2, pair, logistic))
        continuous = tuple(name for name in names if feature_kinds[name] == "continuous")
        for rule in rules or ():
            rungs = tuple(sorted((index, variable) for index, variable in rule["rungs"].items()
                                 if index in trained_classes[1:]))
            unusable = sorted({variable for _, variable in rungs if variable not in continuous})
            if not ordered or not rungs or unusable:
                notices.append(f"Your rule {rule['name']!r} was skipped: "
                               + ("it needs ordered categories." if not ordered else
                                  f"{', '.join(unusable)} is not a usable continuous variable." if unusable
                                  else "none of its categories has labels."))
                continue
            used = tuple(dict.fromkeys(variable for _, variable in rungs))
            evaluate(_Candidate(0, used, _Ladder(rungs=rungs), rule["name"]))
        if len(target) >= 15:
            for depth in (2, 3, 4):
                evaluate(_Candidate(3, names, DecisionTreeClassifier(max_depth=depth, random_state=seed)))
            evaluate(_Candidate(3, names, _l1_logistic(seed)))
        if len(target) >= 40:
            evaluate(_Candidate(4, names, RandomForestClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=2, random_state=seed)))
            evaluate(_Candidate(4, names, GradientBoostingClassifier(max_depth=2, random_state=seed)))

    tolerance = selection_tolerance(ordered, len(target))
    tried = list(evaluated)
    while evaluated:
        best_loss = min(item[0] for item in evaluated)
        best = min((item for item in evaluated if item[0] <= best_loss + tolerance + 1e-12),
                   key=lambda item: (item[1].level, len(item[1].names), item[0]))
        _, candidate, scores, predictions = best
        try:
            rows = np.concatenate([np.arange(len(target)), np.flatnonzero(alternate >= 0)])
            pipeline = candidate.pipeline(feature_kinds).fit(
                points.loc[:, list(candidate.names)].iloc[rows], trained)
        except _OrdinalFitError:
            ordinal_failed = True
            unfitted.append(candidate)
            evaluated = [item for item in evaluated if item is not best]
        else:
            break
    final_names = candidate.names
    if isinstance(candidate.estimator, _Ladder):
        used = pipeline.named_steps["estimator"].used_
        final_names = tuple(name for name in candidate.names if name in used)
    if trace is not None:
        failed = {id(item) for item in unfitted}
        for item_loss, item_candidate, item_scores, _ in tried:
            if id(item_candidate) in failed:
                continue
            trace.append({"level": item_candidate.level,
                          "variables": final_names if item_candidate is candidate else item_candidate.names,
                          "recipe": (f"your rule {item_candidate.label!r}: " if item_candidate.label else "")
                                    + describe_recipe(item_candidate.estimator), "scores": item_scores,
                          "loss": item_loss, "failed": False, "chosen": item_candidate is candidate,
                          "within_tolerance": item_loss <= best_loss + tolerance + 1e-12})
        for item_candidate in unfitted:
            trace.append({"level": item_candidate.level, "variables": item_candidate.names,
                          "recipe": describe_recipe(item_candidate.estimator), "scores": {},
                          "loss": None, "failed": True, "chosen": False, "within_tolerance": False})
    if ordinal_failed:
        notices.append("Some ordinal logistic candidates could not be fitted reliably.")
    rule = _describe_rule(pipeline, category_names, class_names or {})
    return FittedModel(pipeline, final_names, candidate.level, rule, scores,
                       tuple(str(point_id) for point_id in points.index), predictions), tuple(notices)


def _rule_columns(preprocess: ColumnTransformer, class_names: dict) -> list[tuple]:
    columns = []
    for kind, transform, names in preprocess.transformers_:
        if not names:
            continue
        if kind == "continuous":
            columns.extend((name, None, mean, scale)
                           for name, mean, scale in zip(names, transform.mean_, transform.scale_))
        else:
            for name, codes in zip(names, transform.categories_):
                display = class_names.get(name, {})
                for code in codes:
                    value = int(code)
                    columns.append((name, display.get(value, display.get(str(value), str(value))), 0, 1))
    return columns


def _linear_score(coefs, intercept, columns) -> str:
    terms = []
    for coef, (name, code, mean, scale) in zip(coefs, columns):
        weight = coef / scale
        intercept -= weight * mean
        if weight:
            term = name if code is None else f"[{name} is {code}]"
            terms.append(f" {'+' if weight > 0 else '-'} {abs(weight):.8g} * {term}")
    return f"{intercept:.8g}{''.join(terms)}"


def _describe_rule(pipeline: Pipeline, category_names: tuple[str, ...], class_names: dict) -> str:
    estimator = pipeline.named_steps["estimator"]
    categories = [category_names[index] for index in estimator.classes_]
    if isinstance(estimator, DummyClassifier):
        category = categories[estimator.class_prior_.argmax()]
        return f"Always predict {category!r}."
    if isinstance(estimator, _Ladder):
        return estimator.describe(category_names)
    columns = _rule_columns(pipeline.named_steps["features"], class_names)
    if isinstance(estimator, DecisionTreeClassifier):
        rule = export_text(estimator, feature_names=[f"@{index}" for index in range(len(columns))],
                           class_names=categories, max_depth=estimator.get_depth(), decimals=16)

        def describe_split(match):
            index, comparison, threshold = match.groups()
            name, code, mean, scale = columns[int(index)]
            if code is not None:
                relation = "is" if comparison == ">" else "is not"
                return f"{name} {relation} {code}"
            raw_threshold = float(threshold) * scale + mean
            return f"{name} {comparison} {raw_threshold:.12g}"

        return re.sub(r"(?m)(?<=--- )@(\d+) (<=|>) +(-?\d+\.\d+)$", describe_split, rule).rstrip()
    if isinstance(estimator, _OrdinalLogistic):
        if not estimator.columns_.size:
            return f"Always predict {categories[estimator.class_prior_.argmax()]!r}."
        coefs = estimator.params_[:len(estimator.columns_)]
        score = _linear_score(coefs, 0, [columns[index] for index in estimator.columns_])
        cuts = estimator.model_.transform_threshold_params(estimator.params_)
        intervals = [f"  {name!r}: {low:.8g} to {high:.8g}"
                     for name, low, high in zip(categories, cuts[:-1], cuts[1:])]
        return "\n".join(["Ordinal logistic rule", f"Score = {score}",
                          "Probability = sigmoid(upper cutoff - score) - sigmoid(lower cutoff - score).",
                          "Choose the category with the greatest probability.",
                          *intervals])
    if isinstance(estimator, LogisticRegression):
        scores = [f"  {name!r} = {_linear_score(coefs, intercept, columns)}"
                  for name, coefs, intercept in zip(categories[-len(estimator.coef_):],
                                                     estimator.coef_, estimator.intercept_)]
        if len(estimator.coef_) == 1:
            scores.insert(0, f"  {categories[0]!r} = 0")
        return "\n".join(["Logistic rule. Predict the category with the greatest score.", *scores])
    importance = {}
    for (name, _, _, _), weight in zip(columns, estimator.feature_importances_):
        importance[name] = importance.get(name, 0) + weight
    top = sorted(importance, key=importance.get, reverse=True)[:5]
    return "\n".join(["No simple rule exists for this ensemble. Most important features:",
                      *(f"  {name}: {importance[name]:.3f}" for name in top)])
