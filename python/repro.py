import argparse
import json
import random
import numpy as np
import torch as th
import os
import io
import shutil
import logging
import itertools
import hashlib
from datetime import datetime


class LoggerWriter(io.TextIOBase):
    def __init__(self, logger: logging.Logger, level=logging.INFO):
        self.logger = logger
        self.level = level
        self._buffer = ""

    def write(self, message):
        self._buffer += message
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line:  # skip empty lines if desired
                self.logger.log(self.level, line)
        return len(message)

    def flush(self):
        if self._buffer:
            self.logger.log(self.level, self._buffer)
            self._buffer = ""


def setup_repro():
    """
    Parse CLI args, load config, set seeds, prepare output directory, and configure logging.
    Returns:
        args: parsed arguments
        config: experiment configuration dict
        out_dir: path to output directory
    """
    parser = argparse.ArgumentParser(description="Reproducible experiment setup")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to JSON config file"
    )
    parser.add_argument(
        "--continue-last", action="store_true", help="Continue from last run"
    )
    parser.add_argument("--dry-run", action="store_true", help="Don't execute, just show")
    args = parser.parse_args()

    # load experiment configuration
    config = json.load(open(args.config))

    # set random seeds
    seed = config.get("seed", 1234)
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)

    # prepare output directory
    if args.continue_last:
        output_root = config.get("output_root", "results")
        existing_runs = [
            d
            for d in os.listdir(output_root)
            if os.path.isdir(os.path.join(output_root, d))
            and d.endswith(config.get("experiment_name", "experiment"))
        ]
        if not existing_runs:
            raise ValueError("No existing runs found to continue from.")
        latest_run = sorted(existing_runs)[-1]
        out_dir = os.path.join(output_root, latest_run)
        run_name = latest_run.split("_", 1)[-1]
        print(f"Continuing from last run: {out_dir}")
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_name = config.get("experiment_name", "experiment")
        output_root = config.get("output_root", "results")
        out_dir = os.path.join(output_root, f"{timestamp}_{run_name}")
        os.makedirs(out_dir, exist_ok=True)

    data_dir = os.path.join(out_dir, "data")
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # copy config for record
    if args.continue_last:
        shutil.copy(
            os.path.join(out_dir, "config.json"),
            os.path.join(out_dir, "config_backup.json"),
        )
    shutil.copy(args.config, os.path.join(out_dir, "config.json"))

    # configure logging
    log_file = os.path.join(out_dir, "log.txt")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )
    logger = logging.getLogger()
    logger.info(f"Starting run '{run_name}' with seed={seed}")

    # switch working directory
    # os.chdir(out_dir)

    return args, config, out_dir, data_dir, fig_dir, logger


def get_task_list(config):
    """
    Generate a list of tasks based on the configuration.
    Each task is a dictionary of parameters.
    """
    alg_tasks = []
    for alg, alg_params in config.get("algorithms", {}).items():
        # print(f"Preparing tasks for algorithm: {alg}")
        # print(alg_params)
        keys, values = zip(*alg_params.items())
        alt_tasks = [dict(zip(keys, v)) for v in itertools.product(*values)]
        for t in alt_tasks:
            t["algorithm"] = alg
            alg_tasks.append(t)

    keys, values = zip(*config.get("parameters", {}).items())
    scen_tasks = [dict(zip(keys, v)) for v in itertools.product(*values)]
    tasks = []
    for s in scen_tasks:
        for t in alg_tasks:
            task = s.copy()
            task.update(t)
            tasks.append(task)

    return tasks


def seed_from_task(task_id: str) -> int:
    h = hashlib.blake2b(task_id.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(h, "little", signed=False)
