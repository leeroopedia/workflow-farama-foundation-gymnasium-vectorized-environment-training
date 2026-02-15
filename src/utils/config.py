"""YAML configuration loader with CLI override support."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        path: Path to the YAML config file.

    Returns:
        Parsed configuration as a nested dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded configuration from %s", path)
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    """Build an argument parser with common training overrides.

    Returns:
        An ``ArgumentParser`` with ``--config`` and override flags.
    """
    parser = argparse.ArgumentParser(
        description="Train an A2C agent with vectorized Gymnasium environments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to the YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Override the number of parallel environments",
    )
    parser.add_argument(
        "--n-updates",
        type=int,
        default=None,
        help="Override the number of training updates",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Override the compute device",
    )
    parser.add_argument(
        "--randomize-domain",
        action="store_true",
        default=None,
        help="Enable domain randomization",
    )
    parser.add_argument(
        "--async-envs",
        action="store_true",
        default=None,
        help="Use AsyncVectorEnv instead of SyncVectorEnv",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the random seed",
    )
    return parser


def apply_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply CLI argument overrides to the loaded config.

    Args:
        config: Base configuration dictionary.
        args: Parsed CLI arguments.

    Returns:
        Updated configuration dictionary.
    """
    if args.num_envs is not None:
        config["environment"]["num_envs"] = args.num_envs
    if args.n_updates is not None:
        config["training"]["n_updates"] = args.n_updates
    if args.device is not None:
        config["device"] = args.device
    if args.randomize_domain is not None:
        config["environment"]["randomize_domain"] = args.randomize_domain
    if args.async_envs is not None:
        config["environment"]["vectorization_mode"] = "async"
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    return config
