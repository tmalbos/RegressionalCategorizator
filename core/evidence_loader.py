"""Load the configured evidence hook."""

from collections.abc import Callable
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from random import Random
import sys
from uuid import uuid4


Evidence = tuple[float, float, str]
EvidenceHook = Callable[[float, float], Evidence | None]


def load_evidence_hook(config_path: Path, settings: dict, seed: int) -> EvidenceHook:
    """Return the domain hook or a reproducible mock with about 20% misses."""
    if settings.get("use_mock") is True:
        random = Random(seed)

        def mock(lat: float, lon: float) -> Evidence | None:
            if random.random() < 0.2:
                return None
            return lat, lon, f"geo:{lat},{lon}"

        return mock

    path = config_path.parent / settings["module"]
    spec = spec_from_file_location(f"_domain_evidence_{uuid4().hex}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load evidence module {path}.")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    finally:
        del sys.modules[spec.name]
    hook = getattr(module, "find_valid_evidence", None)
    if not callable(hook):
        raise ValueError(f"Evidence module {path} must define find_valid_evidence(lat, lon).")
    return hook
