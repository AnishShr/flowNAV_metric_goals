"""`metric_goals.py export`: runs/<run>/<model>/model.pt -> model.onnx next to it, for deploy/ (ONNX Runtime with
TensorRT, CUDA or the CPU).

One graph does all a robot needs for a camera frame: the encoders, then every flow step from the given noise to the
paths. In the units of training:
    images   (1, 3 * frames, H, W) float32   RGB, 0-1, oldest frame first, prepared as the training loader does
    goal     (1, 2) float32                  forward, left: metres / metric_waypoint_spacing
    masked   (1,) bool                       true: no goal, undirected exploration
    noise    (1, paths, horizon, 2) float32  standard normal; the same noise gives the same paths
    paths    (1, paths, horizon, 2) float32  waypoints, in the unit of the goal
The settings deploy/ needs (frames, image size, ...) are stored in the file's metadata.
"""
import json

import numpy as np
import torch
import torch.nn as nn

from models import GENERATORS
from train import folder, load_model

INPUTS = ("images", "goal", "masked", "noise")


class Policy(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, goal, masked, noise):
        return self.model.sample(images, goal, masked, paths=noise.shape[1], noise=noise)


def export(config, which):
    import onnx
    import onnxruntime as ort
    cfg = config["export"]
    for generator in GENERATORS if which == "all" else [which]:
        source = folder(config, generator) / "model.pt"
        if not source.exists():
            raise SystemExit(f"no {source}: train {generator} first, or copy its model.pt there")
        model, state = load_model(source, torch.device("cpu"))
        model.encoder.image_encoder.set_swish(memory_efficient=False)     # its memory-saving Swish can't be exported
        trained = state["config"]
        frames, horizon = trained["labels"]["context_size"] + 1, trained["labels"]["len_traj_pred"]
        width, height = trained["loader"]["image_size"]
        random = torch.Generator().manual_seed(cfg["seed"])
        inputs = (torch.rand(1, 3 * frames, height, width, generator=random), torch.tensor([[8.0, 3.0]]),
                  torch.tensor([False]), torch.randn(1, cfg["paths"], horizon, 2, generator=random))
        target = source.with_name("model.onnx")
        torch.onnx.export(Policy(model).eval(), inputs, target, input_names=list(INPUTS), output_names=["paths"],
                          opset_version=cfg["opset"], dynamo=True, external_data=False, verbose=False)

        graph = onnx.load(target)
        facts = {"generator": generator, "run": config["train"]["run"], "epoch": state["epoch"], "frames": frames,
                 "image_width": width, "image_height": height, "horizon": horizon, "paths": cfg["paths"],
                 "sample_steps": trained["model"]["sample_steps"],
                 "metric_waypoint_spacing": {name: d["metric_waypoint_spacing"] for name, d in trained["datasets"].items()}}
        for key, value in facts.items():
            graph.metadata_props.add(key=key, value=json.dumps(value))
        onnx.save(graph, target)

        # The same inputs through ONNX Runtime (CPU) and PyTorch: with the goal, and masked
        options = ort.SessionOptions()
        options.log_severity_level = 3                         # errors only: hides the harmless Mish folding warnings
        session = ort.InferenceSession(str(target), options, providers=["CPUExecutionProvider"])
        largest = 0.0
        for masked in (False, True):
            feed = (*inputs[:2], torch.tensor([masked]), inputs[3])
            with torch.no_grad():
                expected = Policy(model)(*feed).numpy()
            got = session.run(None, dict(zip(INPUTS, (t.numpy() for t in feed))))[0]
            largest = max(largest, float(np.abs(got - expected).max()))
        verdict = "OK" if largest <= cfg["tolerance"] else f"more than {cfg['tolerance']}: do not use it"
        print(f"{generator}: {target} ({target.stat().st_size / 1e6:.0f} MB), epoch {state['epoch']}; "
              f"ONNX Runtime vs PyTorch: largest difference {largest:.1e} waypoints, {verdict}", flush=True)
        if largest > cfg["tolerance"]:
            raise SystemExit(1)
