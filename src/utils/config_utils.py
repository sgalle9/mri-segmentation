import argparse
import ast
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from numpy.random import default_rng
from torch import manual_seed


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-c",
        "--config",
        type=str,
        help="Path to configuration file.",
        required=True,
        # default="./configs/config.yaml",
    )

    return parser.parse_args()


def tuple_constructor(loader, node):
    """Constructs a python tuple from a YAML string."""
    try:
        return ast.literal_eval(node.value)
    except (ValueError, SyntaxError):
        return node.value


yaml.add_constructor("!tuple", tuple_constructor, Loader=yaml.SafeLoader)


def tuple_representer(dumper, data):
    """Represents a python tuple as a !tuple tagged YAML string."""
    return dumper.represent_scalar("!tuple", str(data))


yaml.add_representer(tuple, tuple_representer, Dumper=yaml.SafeDumper)


def _apply_mode_presets(config: dict):
    """Modifies the config dictionary in-place based on the run mode."""
    mode = config.get("mode")

    if mode == "debug":
        config["trainer"]["fast_dev_run"] = True
        config["trainer"]["overfit_batches"] = 0.0
        config["trainer"]["enable_checkpointing"] = False
        config["lr_monitor"]["enable"] = False
        config["early_stopping"]["enable"] = False
        config["profiler"]["enable"] = False

    elif mode == "profile":
        params = config["profiler"]["schedule_params"]
        min_steps = params["skip_first"] + params["repeat"] * (params["wait"] + params["warmup"] + params["active"])
        if config["trainer"]["fast_dev_run"] <= min_steps:
            config["trainer"]["fast_dev_run"] = min_steps + 1  # Add an extra run for good measure.
        config["trainer"]["overfit_batches"] = 0.0
        config["trainer"]["enable_checkpointing"] = False
        config["lr_monitor"]["enable"] = False
        config["early_stopping"]["enable"] = False
        config["profiler"]["enable"] = True

    elif mode == "overfit":
        config["trainer"]["fast_dev_run"] = False
        if config["trainer"]["overfit_batches"] == 0.0:
            config["trainer"]["overfit_batches"] = 1
        config["lr_monitor"]["enable"] = True
        config["early_stopping"]["enable"] = True
        config["profiler"]["enable"] = False
        config["train_loader"]["shuffle"] = False

    elif mode == "train":
        config["trainer"]["fast_dev_run"] = False
        config["trainer"]["overfit_batches"] = 0.0
        config["trainer"]["enable_checkpointing"] = True
        config["lr_monitor"]["enable"] = True
        config["profiler"]["enable"] = False

    else:
        print(f"Unknown mode '{mode}' specified. No presets will be applied.")


def load_config() -> dict[str, Any]:
    """Load YAML configuration file."""
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    _apply_mode_presets(config)

    # NOTE: Disable the progress bar when saving the output (stdout & stderr) to a file for a non-interactive run.
    # This will keep the log file readable and clear.
    if not sys.stdout.isatty():
        config["trainer"]["enable_progress_bar"] = False

    if config.get("experiment") and config.get("mode") != "debug":
        if config.get("run_id") is None:
            config["run_id"] = datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")

        file_path = Path(f"{config['output_dir']}/{config['experiment']}/{config['run_id']}/config.yaml")
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False)

    return config


def handle_reproducibility(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    rs_numpy = default_rng(seed)
    rs_torch = manual_seed(seed)

    # Warning: the settings commented below may slow down the execution time.

    # # PyTorch will only use deterministic operations.
    # # If no deterministic alternative exist, an error will be raised.
    # torch.use_deterministic_algorithms(True)

    # # Reproducibility when using GPUs

    # # Choice of algorithms (in `cuDNN`) is deterministic.
    # torch.backends.cudnn.benchmark = False

    # # Algorithms themselves (only the ones in `cuDNN`) are deterministic.
    # torch.backends.cudnn.deterministic = True

    # In some CUDA versions:
    # - Set the CUBLAS_WORKSPACE_CONFIG environment variable.
    # - Be aware that RNN and LSTM networks may have non-deterministic behavior.

    return rs_numpy, rs_torch
