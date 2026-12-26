"""CLI and Jupyter-callable config inspection, diffing, and validation tools."""

import argparse
from pathlib import Path
from typing import Any

import yaml

from utility.config_io import DEFAULT_CONFIG_DIR
from utility.config_loader import (
    DEFAULT_EXPERIMENTS_DIR,
    list_available_experiments,
    load_config,
    resolve_experiment_path,
)


class _UnsetType:
    """Sentinel representing an absent key in config diffs."""

    def __repr__(self) -> str:
        return "<unset>"


UNSET = _UnsetType()


def _resolve_target_path(
    target: str | Path,
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
    base_dir: str | Path = DEFAULT_CONFIG_DIR,
) -> Path:
    """Resolve 'base', experiment name, or YAML path to an existing file."""
    target_str = str(target).strip()
    if target_str.lower() == "base":
        base_cfg = Path(base_dir) / "config.yaml"
        if not base_cfg.is_file():
            raise FileNotFoundError(
                f"Base configuration not found at '{base_cfg}'."
            )
        return base_cfg
    return resolve_experiment_path(
        target_str,
        cli_args=["--experiment", target_str],
        experiments_dir=experiments_dir,
    )


def _flatten_dict(
    data: dict[str, Any], prefix: str = ""
) -> dict[str, Any]:
    """Flatten nested dictionaries into dot-separated key -> value pairs."""
    flat: dict[str, Any] = {}
    for key, val in data.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(val, dict) and val:
            flat.update(_flatten_dict(val, dotted))
        else:
            flat[dotted] = val
    return flat


def _format_diff_value(val: Any) -> str:
    """Format a config value compactly for diff output."""
    if val is UNSET:
        return "<unset>"
    return repr(val)


def list_experiments(
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
    *,
    print_output: bool = True,
) -> list[str]:
    """List available experiment YAML names in experiments_dir."""
    experiments = list_available_experiments(experiments_dir)
    if print_output:
        if experiments:
            print("Available experiments:")
            for name in experiments:
                print(f"  - {name}")
        else:
            print(f"No experiment YAML files found in '{experiments_dir}'.")
    return experiments


def show_config(
    experiment: str | Path,
    *,
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
    base_dir: str | Path = DEFAULT_CONFIG_DIR,
    print_output: bool = True,
) -> dict[str, Any]:
    """Load, validate, and optionally print a resolved config as YAML."""
    target_path = _resolve_target_path(experiment, experiments_dir, base_dir)
    resolved = load_config(target_path, base_dir=base_dir, validate=True)
    if print_output:
        print(f"# Resolved config for: {target_path.as_posix()}")
        print(yaml.safe_dump(resolved, sort_keys=False, default_flow_style=False))
    return resolved


def diff_configs(
    exp_a: str | Path,
    exp_b: str | Path = "base",
    *,
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
    base_dir: str | Path = DEFAULT_CONFIG_DIR,
    print_output: bool = True,
) -> dict[str, tuple[Any, Any]]:
    """Compute and optionally print key-level differences between two configs.

    Defaults ``exp_b`` to ``'base'`` so ``diff_configs('nmg')`` compares the
    experiment against ``config/config.yaml``.
    """
    path_a = _resolve_target_path(exp_a, experiments_dir, base_dir)
    path_b = _resolve_target_path(exp_b, experiments_dir, base_dir)
    cfg_a = load_config(path_a, base_dir=base_dir, validate=True)
    cfg_b = load_config(path_b, base_dir=base_dir, validate=True)

    flat_a = _flatten_dict(cfg_a)
    flat_b = _flatten_dict(cfg_b)
    diffs: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(flat_a.keys()) | set(flat_b.keys())):
        val_a = flat_a.get(key, UNSET)
        val_b = flat_b.get(key, UNSET)
        if val_a != val_b:
            diffs[key] = (val_a, val_b)

    if print_output:
        label_a = str(exp_a)
        label_b = str(exp_b)
        print(f"Config diff: '{label_a}' vs '{label_b}' ({len(diffs)} key(s)):")
        if not diffs:
            print("  (no differences)")
        for key in sorted(diffs.keys()):
            val_a, val_b = diffs[key]
            print(
                f"  {key}:\n"
                f"    {label_a}: {_format_diff_value(val_a)}\n"
                f"    {label_b}: {_format_diff_value(val_b)}"
            )
    return diffs


def validate_experiments(
    target: str | Path | None = None,
    *,
    all_experiments: bool = False,
    experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
    base_dir: str | Path = DEFAULT_CONFIG_DIR,
    print_output: bool = True,
) -> dict[str, bool]:
    """Validate one experiment or all experiments in experiments_dir."""
    if all_experiments or target is None:
        names = list_available_experiments(experiments_dir)
        targets = [Path(experiments_dir) / f"{name}.yaml" for name in names]
    else:
        targets = [_resolve_target_path(target, experiments_dir, base_dir)]

    if not targets:
        raise FileNotFoundError(
            f"No experiment YAML files found in '{experiments_dir}'."
        )

    results: dict[str, bool] = {}
    for path in targets:
        load_config(path, base_dir=base_dir, validate=True)
        results[path.stem] = True
        if print_output:
            print(f"[OK] {path.as_posix()}")
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for config inspection commands."""
    parser = argparse.ArgumentParser(
        prog="python -m utility.config_cli",
        description="Inspect, diff, and validate GGRD-SP experiment configs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List available experiment configs.")

    show_p = sub.add_parser("show", help="Print fully resolved config YAML.")
    show_p.add_argument("experiment", help="Experiment name, 'base', or path.")

    diff_p = sub.add_parser(
        "diff", help="Diff two configs (defaults second target to 'base')."
    )
    diff_p.add_argument("exp_a", help="First experiment name or path.")
    diff_p.add_argument(
        "exp_b",
        nargs="?",
        default="base",
        help="Second experiment name, 'base' (default), or path.",
    )

    val_p = sub.add_parser("validate", help="Validate experiment config(s).")
    val_p.add_argument("target", nargs="?", help="Experiment name or path.")
    val_p.add_argument(
        "--all",
        action="store_true",
        dest="all_experiments",
        help="Validate all experiments in experiments/.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for config inspection and validation."""
    args = _build_arg_parser().parse_args(argv)
    if args.command == "list":
        list_experiments()
    elif args.command == "show":
        show_config(args.experiment)
    elif args.command == "diff":
        diff_configs(args.exp_a, args.exp_b)
    elif args.command == "validate":
        validate_experiments(args.target, all_experiments=args.all_experiments)


if __name__ == "__main__":
    main()
