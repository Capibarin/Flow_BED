"""Write a run's config: a base YAML config with some of its keys replaced.

    python runs/sbatches/make_config.py BASE OUT [MAPPING ...]

Each MAPPING is a YAML mapping such as "{sigma: 1.0, m: 1e-2}" or "detach_policy_input: true", applied in order.
Only keys of BASE may be replaced, so a typo is an error here rather than in the training job.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        sys.exit(__doc__)
    base, out, *mappings = argv
    cfg = yaml.safe_load(Path(base).read_text())
    for text in mappings:
        changes = yaml.safe_load(text) or {}
        if not isinstance(changes, dict):
            sys.exit(f"not a YAML mapping: {text!r}")
        unknown = sorted(set(changes) - set(cfg))
        if unknown:
            sys.exit(f"{base} has no keys {unknown}")
        cfg.update(changes)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(f"# written by runs/sbatches/make_config.py from {base}\n" + yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    main(sys.argv[1:])
