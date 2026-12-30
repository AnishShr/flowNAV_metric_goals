"""The exported models (model.onnx) with ONNX Runtime: TensorRT, CUDA or the CPU, the first one that loads."""
import json
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROVIDERS = {"tensorrt": "TensorrtExecutionProvider", "cuda": "CUDAExecutionProvider", "cpu": "CPUExecutionProvider"}
SHORT = {value: key for key, value in PROVIDERS.items()}
INPUTS = ("images", "goal", "masked", "noise")


def load_libraries(names):
    """CUDA, cuDNN and TensorRT come as pip packages: load them before ONNX Runtime looks for them."""
    import onnxruntime as ort
    if "tensorrt" in names:
        try:
            import tensorrt  # noqa: F401  loads libnvinfer, which ONNX Runtime's TensorRT provider then finds
        except ImportError:
            print("no `tensorrt` package: TensorRT will not load")
    if {"tensorrt", "cuda"} & set(names):
        ort.preload_dlls()


def prepare(image, size):
    """PIL image -> (3, H, W) float32, 0-1, as the training loader: centre crop to 4:3, then resize (bicubic)."""
    image = image.convert("RGB")
    w, h = image.size
    cw, ch = (int(h * 4 / 3), h) if w > h else (w, int(w * 3 / 4))
    left, top = int(round((w - cw) / 2.0)), int(round((h - ch) / 2.0))
    image = image.crop((left, top, left + cw, top + ch)).resize(size, Image.BICUBIC)
    return np.asarray(image, np.float32).transpose(2, 0, 1) / 255


class Model:
    """One model.onnx. Call it with the inputs of export.py; it returns (paths, horizon, 2) in waypoints."""

    def __init__(self, name, path, runtime):
        import onnxruntime as ort
        self.name, self.path = name, Path(path)
        if not self.path.exists():
            raise SystemExit(f"no {self.path}: run `metric_goals.py export` first, or copy model.onnx there")
        providers = []
        for key in runtime["providers"]:
            if PROVIDERS[key] not in ort.get_available_providers():
                print(f"{name}: this ONNX Runtime has no {key} provider")
            elif key == "tensorrt":
                cache = Path(runtime["engine_cache"]) / name
                cache.mkdir(parents=True, exist_ok=True)
                providers.append((PROVIDERS[key], {
                    "trt_fp16_enable": runtime["tensorrt_fp16"], "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(cache), "trt_timing_cache_enable": True,
                    "trt_timing_cache_path": str(cache)}))
            elif key == "cuda":
                providers.append((PROVIDERS[key], {"use_tf32": int(runtime["cuda_tf32"])}))
            else:
                providers.append(PROVIDERS[key])
        options = ort.SessionOptions()
        options.log_severity_level = 3                     # errors only
        profile = Path(tempfile.mkdtemp())
        options.enable_profiling = True                    # for the first call only: which provider runs what
        options.profile_file_prefix = str(profile / "profile")
        started = time.perf_counter()
        self.session = ort.InferenceSession(str(self.path), options, providers=providers)
        meta = {k: json.loads(v) for k, v in self.session.get_modelmeta().custom_metadata_map.items()}
        self.meta = meta
        self.frames, self.horizon, self.paths = meta["frames"], meta["horizon"], meta["paths"]
        self.size = (meta["image_width"], meta["image_height"])
        zeros = (np.zeros((1, 3 * self.frames, self.size[1], self.size[0]), np.float32), np.ones((1, 2), np.float32),
                 np.zeros(1, bool), np.zeros((1, self.paths, self.horizon, 2), np.float32))
        self(*zeros)                                       # TensorRT builds its engine here (minutes the first time)
        self.load_s = time.perf_counter() - started
        self.placement = self._placement(self.session.end_profiling())
        shutil.rmtree(profile, ignore_errors=True)

    def __call__(self, images, goal, masked, noise):
        return self.session.run(None, dict(zip(INPUTS, (images, goal, masked, noise))))[0][0]

    @staticmethod
    def _placement(profile):
        """'tensorrt: 1 part; cuda: 3 nodes (Mish)': where the graph's nodes ran, from ONNX Runtime's profile."""
        nodes, ops = {}, defaultdict(set)
        for event in json.loads(Path(profile).read_text()):
            args = event.get("args", {})
            if event.get("cat") == "Node" and event["name"].endswith("_kernel_time") and "provider" in args:
                nodes[event["name"]] = args["provider"]
                ops[args["provider"]].add(args.get("op_name", "?"))
        os.remove(profile)
        parts = []
        for rank, (provider, n) in enumerate(Counter(nodes.values()).most_common()):
            unit = "part" if provider == PROVIDERS["tensorrt"] else "node"
            part = f"{SHORT.get(provider, provider)}: {n} {unit}{'s' * (n > 1)}"
            if rank:                                       # what the main provider left to this one
                part += f" ({', '.join(sorted(ops[provider])[:8])})"
            parts.append(part)
        return "; ".join(parts)

    @property
    def providers(self):
        return [SHORT.get(p, p) for p in self.session.get_providers()]
