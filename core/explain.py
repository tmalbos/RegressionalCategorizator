"""Describe what the model search tried, ignored and chose for the current labels."""

from pathlib import Path

import numpy as np
import pandas as pd

from .categories import label_categories
from .modeling import FittedModel, selection_tolerance


_LEVELS = {0: "your own rule", 1: "one variable", 2: "two variables", 3: "all variables", 4: "all variables, many models"}
_STUCK_SHARE = 0.25
_LISTED = 12


def _names(variables: tuple[str, ...], limit: int = 3) -> str:
    if not variables:
        return "none"
    return " + ".join(variables) if len(variables) <= limit else f"{len(variables)} variables"


def _stuck(values: pd.DataFrame, kinds: dict[str, str]) -> list[str]:
    lines = []
    for name, kind in kinds.items():
        if kind != "continuous" or values[name].nunique() <= 1:
            continue
        grouped = values[name].map(lambda value: float(f"{value:.3g}"))
        value, count = grouped.value_counts().index[0], grouped.value_counts().iloc[0]
        if count / len(values) >= _STUCK_SHARE:
            lines.append(f"  {name}: {count} of {len(values)} places read about {value:g}")
    return lines


def _lookalikes(values: pd.DataFrame, kinds: dict[str, str], categories: list[tuple[str, ...]]) -> str | None:
    columns = [name for name, kind in kinds.items() if kind == "continuous" and values[name].nunique() > 1]
    if len(values) < 5 or not columns:
        return None
    ranks = values[columns].rank(pct=True).to_numpy()
    shared = 0
    for position in range(len(ranks)):
        distance = ((ranks - ranks[position]) ** 2).sum(axis=1)
        distance[position] = np.inf
        shared += bool(set(categories[position]) & set(categories[int(distance.argmin())]))
    return (f"The place that looks most similar by the numbers shares at least one of your categories "
            f"in {shared} of {len(ranks)} cases. That is roughly how consistent your labels are "
            f"with the numbers.")


def explain(output_dir: Path, category_names: tuple[str, ...], ordered: bool, frame: pd.DataFrame,
            values: pd.DataFrame, kinds: dict[str, str], unavailable, model: FittedModel,
            trace: list[dict], batch_id: int) -> str:
    """Write candidates.csv and mistakes.csv under output_dir/explain and return a readable summary."""
    categories = [label_categories(record) for record in frame.to_dict("records")]
    two = sum(len(names) > 1 for names in categories)
    counts = pd.Series([name for names in categories for name in names]).value_counts()
    constant = [name for name in kinds if values[name].nunique() <= 1]
    lines = ["WHAT THE SEARCH WORKS WITH",
             f"Labeled places: {len(frame)} ({two} with two categories), from batches up to {batch_id}.",
             "Places per category (a two-category place counts for both): "
             + ", ".join(f"{name} {counts.get(name, 0)}" for name in category_names),
             f"Variables usable: {len(kinds)}."]
    if constant:
        lines.append(f"Ignored, identical at every labeled place: {', '.join(constant)}.")
    if len(unavailable):
        lines.append(f"Ignored, missing at some labeled places: {', '.join(unavailable)}.")
    stuck = _stuck(values, kinds)
    if stuck:
        lines += ["Worth checking, these variables give the same reading at many places "
                  "(a floor or ceiling can hide real differences):", *stuck]

    tried = [entry for entry in trace if not entry["failed"]]
    failed = [entry for entry in trace if entry["failed"]]
    if not tried or not model.scores:
        lines += ["", "Too few labels to compare recipes yet."]
        return "\n".join(lines)

    unit = "average error in categories" if ordered else "share of places wrong"
    best_entry = min(tried, key=lambda entry: entry["loss"])
    margin = selection_tolerance(ordered, len(frame))
    inside = sorted((entry for entry in tried if entry["within_tolerance"]),
                    key=lambda entry: (entry["level"], len(entry["variables"]), entry["loss"]))
    chosen = next(entry for entry in tried if entry["chosen"])
    lines += ["", "WHAT THE SEARCH TRIED",
              f"Recipes tried: {len(tried)}" + (f" (and {len(failed)} that could not be fitted)" if failed else "") + ".",
              f"Each is scored on places it did not see while learning. Score: {unit} (lower is better). "
              "A guess counts as right if it matches either of a place's categories.",
              "Best of each kind of recipe:"]
    families = {}
    for entry in tried:
        key = (entry["level"], entry["recipe"])
        families.setdefault(key, []).append(entry)
    for (level, recipe), group in sorted(families.items()):
        top = min(group, key=lambda entry: entry["loss"])
        lines.append(f"  {_LEVELS[level]:27} {recipe:44} tried {len(group):3}  best {top['loss']:.3f}  "
                     f"right {top['scores']['accuracy']:.0%}  using {_names(top['variables'])}")

    lines += ["", "WHAT IT CHOSE AND WHY",
              f"Best score of any recipe: {best_entry['loss']:.3f} ({best_entry['recipe']} on "
              f"{_names(best_entry['variables'])}).",
              f"A simpler recipe wins if it is within {margin:.3f} of that. Recipes inside the margin: "
              f"{len(inside)} of {len(tried)}.",
              "Inside the margin, simplest first (fewest variables, plainest kind):"]
    lines.extend(f"  {'-> ' if entry['chosen'] else '   '}{entry['recipe']:44} {_names(entry['variables'], 5):42} "
                 f"score {entry['loss']:.3f}" for entry in inside[:_LISTED])
    if len(inside) > _LISTED:
        lines.append(f"     ... and {len(inside) - _LISTED} more in candidates.csv")
    index = {name: number for number, name in enumerate(category_names)}
    target = frame["category"].map(index).to_numpy()
    second = frame["category_2"] if "category_2" in frame else pd.Series(np.nan, index=frame.index)
    alternate = second.map(index).fillna(-1).astype(np.int64).to_numpy()
    fitted = model.predict(values)
    fitted_right = float(((fitted == target) | (fitted == alternate)).mean())
    lines += [f"Chosen: {chosen['recipe']} on {_names(chosen['variables'], 5)}: {unit} "
              f"{chosen['loss']:.3f}, right {chosen['scores']['accuracy']:.0%} on places it did not see.",
              f"On the places it was fitted on it is right {fitted_right:.0%}. That number is always higher "
              "and is not a fair test; compare rules only on places they did not see.",
              "", "Its rule:", model.rule]

    held_out = model.cv_predictions
    mistakes = pd.DataFrame()
    if held_out is not None:
        wrong_rate = 1 - ((held_out == target) | (held_out == alternate)).mean(axis=0)
        usual = np.array([np.bincount(column).argmax() for column in held_out.T])
        steps = np.minimum(np.abs(usual - target), np.where(alternate >= 0, np.abs(usual - alternate), 99))
        mistakes = pd.DataFrame({
            "point_id": frame.index, "lat": frame["lat"].to_numpy(), "lon": frame["lon"].to_numpy(),
            "labeled": ["; ".join(names) for names in categories],
            "usually_guessed": np.asarray(category_names)[usual], "categories_off": steps,
            "wrong_share_of_held_out_guesses": wrong_rate.round(3), "evidence": frame["evidence"].to_numpy(),
        })
        mistakes = mistakes[wrong_rate >= 0.5].sort_values(
            ["categories_off", "wrong_share_of_held_out_guesses"], ascending=False)
        lines += ["", "PLACES THE CHOSEN RECIPE GETS WRONG WHEN IT DOES NOT SEE THEM",
                  f"{len(mistakes)} of {len(frame)} places are usually guessed wrong."]
        if ordered and len(mistakes):
            near = int((mistakes["categories_off"] == 1).sum())
            lines.append(f"{near} of them are only one category away from what you said.")
        for row in mistakes.head(_LISTED).itertuples():
            off = f", {row.categories_off} away" if ordered else ""
            lines += [f"  {row.point_id}: you said {row.labeled}; guessed {row.usually_guessed}{off}",
                      f"    {row.evidence}"]
        if len(mistakes) > _LISTED:
            lines.append(f"  ... and {len(mistakes) - _LISTED} more in mistakes.csv")
    look = _lookalikes(values, kinds, categories)
    if look:
        lines += ["", look]

    rows = []
    for entry in sorted(tried, key=lambda entry: entry["loss"]) + failed:
        rows.append({"kind_of_recipe": _LEVELS[entry["level"]], "recipe": entry["recipe"],
                     "variables": " + ".join(entry["variables"]), "score": entry["loss"],
                     **{key: value for key, value in entry["scores"].items()},
                     "inside_margin": entry["within_tolerance"], "chosen": entry["chosen"],
                     "could_be_fitted": not entry["failed"]})
    folder = output_dir / "explain"
    folder.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "candidates.csv", index=False)
    mistakes.to_csv(folder / "mistakes.csv", index=False)
    lines += ["", f"Every recipe and every mistake is saved in {folder}"]
    return "\n".join(lines)
