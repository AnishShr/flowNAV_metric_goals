#!/usr/bin/env python3
"""The exported models (model.onnx) on the Jackal, in the deploy env: conda env create -f deploy/environment.yml

  deploy/jackal.py check            the runtime each model gets (TensorRT, CUDA or CPU), its speed, and how far its
                                    paths are from those of the CPU
  deploy/jackal.py replay <bag>     both models on a recorded drive: video, per-frame CSV and summary (replay.py)

  --config deploy/jackal.yaml       the settings
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]                      # policy.py, replay.py; figures.py and labels.py


def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def check(config, models):
    """Speed with the configured runtime, and the largest difference from the CPU on the same random inputs."""
    from policy import Model
    spacing, runs = config["policy"]["metric_waypoint_spacing"], config["check"]["runs"]
    random = np.random.default_rng(0)
    for name, model in models.items():
        inputs = (random.random((1, 3 * model.frames, model.size[1], model.size[0]), np.float32),
                  np.array([[8.0, 3.0]], np.float32), np.zeros(1, bool),
                  random.standard_normal((1, model.paths, model.horizon, 2)).astype(np.float32))
        times = []
        for _ in range(runs):
            started = time.perf_counter()
            paths = model(*inputs)
            times.append((time.perf_counter() - started) * 1e3)
        line = (f"{name}: {model.providers[0]}, {np.median(times):.1f} ms per call (median of {runs}), "
                f"95% under {np.percentile(times, 95):.1f} ms")
        if model.providers[0] != "cpu":
            cpu = Model(name, model.path, {**config["runtime"], "providers": ["cpu"]})
            difference = float(np.abs(paths - cpu(*inputs)).max()) * spacing
            line += f"; largest difference from the CPU {difference * 1000:.1f} mm"
        print(line, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "replay"])
    parser.add_argument("bag", nargs="?", type=Path, help="replay: a ROS 1 .bag file or a ROS 2 bag folder")
    parser.add_argument("--config", type=Path, default=HERE / "jackal.yaml")
    args = parser.parse_args()
    if args.command == "replay" and args.bag is None:
        parser.error("replay needs a bag")
    config = yaml.safe_load(args.config.read_text())
    config["runtime"]["engine_cache"] = str(resolve(config["runtime"]["engine_cache"]))

    from policy import Model, load_libraries
    load_libraries(config["runtime"]["providers"])
    models = {}
    for name, path in config["models"].items():
        new = "tensorrt" in config["runtime"]["providers"] and not any((Path(config["runtime"]["engine_cache"]) / name).glob("*.engine"))
        print(f"{name}: loading {resolve(path)}" + (" (TensorRT builds its engine: minutes, once)" if new else ""),
              flush=True)
        models[name] = model = Model(name, resolve(path), config["runtime"])
        print(f"  ready in {model.load_s:.0f} s on {model.providers[0]}; nodes: {model.placement}", flush=True)
    if args.command == "check":
        return check(config, models)
    import replay
    replay.replay(config, args.bag, models, resolve(config["replay"]["output"]))


if __name__ == "__main__":
    main()
