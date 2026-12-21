"""Read category answers and saved labels that hold one or two categories."""

import re


MAX_CATEGORIES = 2


def _key(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", text).strip().casefold()


def parse_categories(text: str, names: tuple[str, ...], *, allow_numbers: bool = False) -> tuple[str, ...]:
    """Return one or two distinct category names, in the order of the configured names.

    Answers are separated by ';'. Spaces around them are ignored, and a name matches
    whatever its case and whether spaces, underscores or hyphens separate its words.
    """
    chosen = []
    for piece in (piece.strip() for piece in text.split(";")):
        if not piece:
            continue
        if allow_numbers and piece.isdecimal() and 1 <= int(piece) <= len(names):
            name = names[int(piece) - 1]
        elif piece in names:
            name = piece
        else:
            matches = [name for name in names if _key(name) == _key(piece)]
            if len(matches) != 1:
                hint = " Enter a category name or its number." if allow_numbers else ""
                raise ValueError(f"Unknown category {piece!r}.{hint}" if not matches
                                 else f"{piece!r} matches several categories. Type the full name.")
            name = matches[0]
        if name not in chosen:
            chosen.append(name)
    if not chosen:
        raise ValueError("Enter a category name or its number." if allow_numbers else "Enter a category.")
    if len(chosen) > MAX_CATEGORIES:
        raise ValueError(f"Choose at most {MAX_CATEGORIES} categories, separated by ';'.")
    return tuple(sorted(chosen, key=names.index))


def label_categories(label) -> tuple[str, ...]:
    """Return the one or two categories saved in a label row."""
    categories = [label["category"]]
    second = label.get("category_2")
    if isinstance(second, str) and second:
        categories.append(second)
    return tuple(categories)
