"""Parse the repository's JSON and YAML configuration files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path) -> Any:
    """Load one supported configuration file without interpreting its values."""
    content = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(content)
    return yaml.safe_load(content)


def validate_configs(config_dir: Path) -> int:
    if not config_dir.is_dir():
        print(f"[ERROR] Configuration directory does not exist: {config_dir}")
        return 1

    paths = {
        path for path in config_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".yaml", ".yml"}
    }
    paths = sorted(paths)
    if not paths:
        print(f"[ERROR] No JSON or YAML configuration files found in {config_dir}")
        return 1

    errors = 0
    for path in paths:
        try:
            config = load_config(path)
            if not isinstance(config, dict):
                raise TypeError("configuration root must be a mapping/object")
        except (OSError, json.JSONDecodeError, yaml.YAMLError, TypeError) as error:
            print(f"[ERROR] {path}: {error}")
            errors += 1
        else:
            print(f"[OK] {path}")

    if errors:
        print(f"[FAIL] {errors} configuration file(s) are invalid.")
        return 1

    print(f"[SUCCESS] {len(paths)} configuration files parsed.")
    return 0


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config_dir",
        nargs="?",
        type=Path,
        default=repo_root / "configs",
        help="Directory to recursively validate (default: repository configs/)",
    )
    args = parser.parse_args()
    return validate_configs(args.config_dir)


if __name__ == "__main__":
    raise SystemExit(main())
