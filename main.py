"""Command-line interface for the classifier."""

import argparse
from pathlib import Path

from core.categories import parse_categories
from core.session import Session, init_project
from core.stopping import FAILURE_MESSAGE


def _init(config_path: Path) -> None:
    result = init_project(config_path)
    print(result.layer_summary)
    run = result.feature_run
    for kind in ("continuous", "categorical"):
        names = [feature.name for feature in run.features.values() if feature.kind == kind]
        print(f"{kind.capitalize()} features ({len(names)}):")
        for name in names:
            print(f"  {name}")
    print(f"Feature cache: {run.loaded} loaded, {run.computed} computed")
    for warning in run.warnings:
        print(f"Warning: {warning}")
    pool = result.pool
    action = "loaded from" if pool.loaded else "saved to"
    print(f"Pool: {len(pool.points):,} points {action} {pool.path}")
    if len(pool.points) < pool.requested_size:
        print(f"Warning: requested {pool.requested_size:,} points, but only "
              f"{len(pool.points):,} pixels have all features valid.")


def _print_categories(names: tuple[str, ...]) -> None:
    print("Categories")
    for number, name in enumerate(names, 1):
        print(f"  {number}. {name}")


def _category(answer: str, names: tuple[str, ...]) -> str:
    return "; ".join(parse_categories(answer, names, allow_numbers=True))


def _next(config_path: Path) -> None:
    session = Session(config_path)
    items = session.get_current_batch()
    status = session.get_status()
    batch_id = status["current_batch"]
    if batch_id is None:
        if status["stop_verdict"] in ("CONVERGED", "FAILING", "STOP"):
            _print_stopping(status)
        else:
            print("No eligible points remain.")
        return

    if items:
        print(f"Batch {batch_id} ({len(items)} unanswered)")
        for number, item in enumerate(items, 1):
            print(f"{number}. {item['point_id']} ({item['lat']:.6f}, {item['lon']:.6f})")
            print(item["evidence"])
        _print_categories(session.category_names)
        print("Enter s to skip a point or q to quit. If a place could be two categories, "
              "enter both separated by ;")
        for number, item in enumerate(items, 1):
            while True:
                try:
                    answer = input(f"Point {number}: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nProgress saved. Run next to resume this batch.")
                    return
                if answer == "q":
                    print("Progress saved. Run next to resume this batch.")
                    return
                try:
                    category = None if answer == "s" else _category(answer, session.category_names)
                except ValueError as error:
                    print(error)
                    continue
                session.submit_label(item["point_id"], category)
                break

    session.finish_batch()
    print(f"Batch {batch_id} complete.")
    status = session.get_status()
    _print_model(status)
    _print_stopping(status)


def _print_model(status: dict) -> None:
    for warning in status["model_warnings"]:
        print(f"Warning: {warning}")
    if status["model_rule"]:
        print("Model rule")
        print(status["model_rule"])
    else:
        print("Model rule unavailable.")
    scores = status["scores"] or {}
    if scores:
        print("Cross-validated scores")
        for key, name in (("mean_absolute_category_error", "Mean absolute category error"),
                          ("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")):
            if key in scores:
                print(f"  {name}: {scores[key]:.3f}")
    else:
        print("Cross-validated scores unavailable.")


def _print_stopping(status: dict, *, show_counts: bool = True) -> None:
    verdict = status["stop_verdict"]
    print(f"Stop verdict: {verdict or 'Unavailable'}")
    if status["agreement"] is not None:
        print(f"Agreement before labeling: {status['agreement']:.1%} "
              f"across {status['agreement_prediction_count']} predictions")
    if status["agreement_within_one"] is not None:
        print(f"Agreement within one category: {status['agreement_within_one']:.1%}")
    if verdict == "CONTINUE":
        for reason in status["stop_reasons"]:
            print(f"Not converged yet: {reason}")
    if verdict == "CONTINUE" and show_counts:
        counts = ", ".join(f"{name} {count}" for name, count in status["labels_per_category"].items())
        print(f"Labels per category: {counts}")
    elif verdict == "FAILING":
        print(FAILURE_MESSAGE)
        for point in status["misclassified"]:
            print(f"  {point['point_id']} was labeled {point['category']!r}. "
                  f"The model predicts {point['prediction']!r}.")
            print(point["evidence"])
        print("Use relabel to correct a saved label.")


def _status(config_path: Path) -> None:
    status = Session(config_path).get_status()
    print(f"Labels: {status['label_count']}")
    for category, count in status["labels_per_category"].items():
        print(f"  {category}: {count}")
    print(f"Completed batches: {status['completed_batches']}")
    if status["current_batch"] is not None:
        print(f"Pending batch: {status['current_batch']}")
    _print_model(status)
    _print_stopping(status, show_counts=False)


def _relabel(config_path: Path, point_id: str) -> None:
    session = Session(config_path)
    _print_categories(session.category_names)
    print("Enter q to quit. Enter two categories separated by ; if it could be either.")
    while True:
        try:
            answer = input(f"New category for {point_id}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if answer == "q":
            return
        try:
            category = _category(answer, session.category_names)
        except ValueError as error:
            print(error)
            continue
        session.relabel(point_id, category)
        print(f"Saved {'categories' if ';' in category else 'category'} {category!r} for {point_id}.")
        return


def _report(config_path: Path) -> None:
    folder = Session(config_path).write_report()
    print(f"Report written to {folder}")


def _explain(config_path: Path) -> None:
    print(Session(config_path).explain())


def main() -> None:
    parser = argparse.ArgumentParser(description="Active-learning geospatial classifier")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run, help_text in (
        ("init", _init, "Align layers, compute features, and build the candidate pool"),
        ("next", _next, "Start or resume the next labeling batch"),
        ("status", _status, "Show labels and batch progress"),
        ("report", _report, "Export the model, validation results, and classified map"),
        ("explain", _explain, "Show what the model search tried, ignored and chose"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", type=Path, required=True)
        command.set_defaults(run=run)
    relabel = commands.add_parser("relabel", help="Change a saved label")
    relabel.add_argument("--config", type=Path, required=True)
    relabel.add_argument("point_id")
    relabel.set_defaults(run=_relabel)
    args = parser.parse_args()
    try:
        if args.command == "relabel":
            args.run(args.config, args.point_id)
        else:
            args.run(args.config)
    except (OSError, ValueError, NotImplementedError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
