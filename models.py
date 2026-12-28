"""FlowNav with a metric goal, and two interchangeable waypoint generators.

Everything but the generator is the same in both models: image encoder, depth encoder, transformer, flow matching.

    unet      FlowNav's 1D U-Net; it sees the scene as one averaged vector, plus the goal token
    decoder   a transformer in the style of LiMo (arXiv 2601.17815): each waypoint is a query that looks at the
              separate scene tokens and at the image patches of the depth encoder

Adapted from FlowNav (https://github.com/utn-air/flownav, MIT License, Copyright (c) 2025 UTN Artifical Intelligence and Robotics Lab).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from depth_anything_v2.dinov2 import DINOv2
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from efficientnet_pytorch import EfficientNet

GENERATORS = ("unet", "decoder")


def group_norm(module):
    """BatchNorm -> GroupNorm everywhere, as FlowNav."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.GroupNorm(child.num_features // 16, child.num_features))
        else:
            group_norm(child)
    return module


class GoalEncoder(nn.Module):
    """Metric goal (forward, left) -> one token. Replaces the EfficientNet that read the goal image."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.no_goal = nn.Parameter(0.02 * torch.randn(dim))

    def forward(self, goal, masked):
        distance = goal.norm(dim=-1, keepdim=True)
        direction = goal / distance.clamp(min=1e-6)
        token = self.net(torch.cat([torch.log1p(distance), direction], dim=-1))
        return torch.where(masked[:, None], self.no_goal.to(token.dtype), token)


class Encoder(nn.Module):
    """Images and goal -> tokens (B, context_size + 3, dim), goal last, and depth patches (B, 49, 384)."""

    def __init__(self, cfg, context_size):
        super().__init__()
        dim = cfg["encoding_size"]
        self.image_encoder = group_norm(EfficientNet.from_name("efficientnet-b0", in_channels=3))
        self.image_out = nn.Linear(self.image_encoder._fc.in_features, dim)
        self.image_encoder._fc = nn.Identity()                             # its ImageNet classifier is not used
        self.depth_encoder = DINOv2(model_name="vits").requires_grad_(False)
        pool = cfg["depth_pool"]
        self.depth_out = nn.Sequential(nn.AdaptiveAvgPool1d(pool), nn.Flatten(), nn.Linear(384 * pool, dim))
        self.goal_encoder = GoalEncoder(dim)
        position = torch.arange(context_size + 3)[:, None] * torch.exp(
            torch.arange(0, dim, 2) * (-math.log(10000) / dim))
        self.register_buffer("position", torch.stack([position.sin(), position.cos()], dim=-1).flatten(1))
        layer = nn.TransformerEncoderLayer(dim, cfg["heads"], cfg["ff_factor"] * dim, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)

    def train(self, mode=True):
        super().train(mode)
        self.depth_encoder.eval()                                          # frozen
        return self

    def forward(self, images, goal, masked):
        batch, frames = images.shape[:2]
        features = self.image_encoder.extract_features(images.flatten(0, 1)).mean(dim=(2, 3))
        frame_tokens = self.image_out(self.image_encoder._dropout(features)).unflatten(0, (batch, frames))
        with torch.no_grad():                                              # 96 -> 98 pixels: 7 x 7 patches of 14
            patches = self.depth_encoder.get_intermediate_layers(F.pad(images[:, -1], (1, 1, 1, 1)), [11])[0]
        depth_token = self.depth_out(patches.transpose(1, 2))
        goal_token = self.goal_encoder(goal, masked)
        tokens = torch.cat([frame_tokens, depth_token[:, None], goal_token[:, None]], dim=1)
        return self.transformer(tokens + self.position), patches


class UNetGenerator(nn.Module):
    def __init__(self, cfg, horizon):
        super().__init__()
        self.net = ConditionalUnet1D(input_dim=2, global_cond_dim=2 * cfg["encoding_size"], **cfg["unet"])

    def condition(self, tokens, patches):
        # FlowNav averages the goal in with the other tokens. The goal keeps its own half here: it is the only
        # thing that says where to go, and the decoder gets it directly too.
        return torch.cat([tokens[:, :-1].mean(dim=1), tokens[:, -1]], dim=-1)

    def forward(self, x, t, condition):
        return self.net(x, t, global_cond=condition)


class DecoderGenerator(nn.Module):
    def __init__(self, cfg, horizon):
        super().__init__()
        dim = self.dim = cfg["encoding_size"]
        self.patch_in = nn.Linear(384, dim)
        self.patch_position = nn.Parameter(0.02 * torch.randn(49, dim))
        self.waypoint_in = nn.Linear(2, dim)
        self.waypoint_out = nn.Linear(dim, 2)
        self.waypoint_position = nn.Parameter(0.02 * torch.randn(horizon, dim))
        self.time = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        layer = nn.TransformerDecoderLayer(dim, cfg["decoder"]["heads"], cfg["ff_factor"] * dim, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.net = nn.TransformerDecoder(layer, cfg["decoder"]["layers"], norm=nn.LayerNorm(dim))

    def condition(self, tokens, patches):
        return torch.cat([self.patch_in(patches) + self.patch_position, tokens], dim=1)      # goal stays last

    def forward(self, x, t, condition):
        frequency = torch.exp(-math.log(10000) * torch.arange(self.dim // 2, device=x.device) / (self.dim // 2))
        angle = 1000 * t[:, None] * frequency
        time = self.time(torch.cat([angle.sin(), angle.cos()], dim=-1))
        queries = self.waypoint_in(x) + self.waypoint_position + (time + condition[:, -1])[:, None]
        return self.waypoint_out(self.net(queries, condition))


class MetricFlowNav(nn.Module):
    """Images are 0-1, (B, 3 * frames, H, W), oldest first. Goals and paths are in the robot frame, forward and
    left, divided by the metres per waypoint. `masked` (B, bool) hides the goal: undirected exploration."""

    def __init__(self, generator, config):
        super().__init__()
        cfg, self.horizon = config["model"], config["labels"]["len_traj_pred"]
        self.sample_steps = cfg["sample_steps"]
        self.encoder = Encoder(cfg, config["labels"]["context_size"])
        dim = cfg["encoding_size"]
        self.distance = nn.Sequential(nn.Linear(2 * dim, dim // 4), nn.ReLU(), nn.Linear(dim // 4, dim // 16),
                                      nn.ReLU(), nn.Linear(dim // 16, 1))
        # Last, so that with one seed both models start with the same weights everywhere else
        self.generator = {"unet": UNetGenerator, "decoder": DecoderGenerator}[generator](cfg, self.horizon)
        for name, value in (("mean", [0.485, 0.456, 0.406]), ("std", [0.229, 0.224, 0.225])):
            self.register_buffer(name, torch.tensor(value).view(3, 1, 1), persistent=False)
        low, high = torch.tensor(cfg["action_min"]), torch.tensor(cfg["action_max"])
        self.register_buffer("step_centre", (low + high) / 2, persistent=False)
        self.register_buffer("step_half", (high - low) / 2, persistent=False)

    def load_depth_weights(self, path):
        """The DINOv2 encoder inside a Depth Anything V2 checkpoint."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.encoder.depth_encoder.load_state_dict(
            {k.removeprefix("pretrained."): v for k, v in state.items() if k.startswith("pretrained.")})

    def encode(self, images, goal, masked):
        images = (images.unflatten(1, (-1, 3)) - self.mean) / self.std
        tokens, patches = self.encoder(images, goal, masked)
        summary = torch.cat([tokens[:, :-1].mean(dim=1), tokens[:, -1]], dim=-1)
        return self.generator.condition(tokens, patches), summary

    def losses(self, images, goal, path, log_steps, masked):
        """Flow-matching loss, and FlowNav's auxiliary loss on the number of steps to the goal."""
        condition, summary = self.encode(images, goal, masked)
        steps = torch.diff(path, dim=1, prepend=torch.zeros_like(path[:, :1]))
        target = (steps - self.step_centre) / self.step_half
        noise = torch.randn_like(target)
        t = torch.rand(len(target), device=target.device)
        x = torch.lerp(noise, target, t[:, None, None])
        flow = F.mse_loss(self.generator(x, t, condition).float(), target - noise)
        seen = ~masked
        error = (self.distance(summary).squeeze(-1).float() - log_steps) ** 2
        return flow, (error * seen).sum() / seen.sum().clamp(min=1)

    @torch.no_grad()
    def sample(self, images, goal, masked=None, paths=1, noise=None):
        """(B, paths, horizon, 2) waypoints: noise carried along the learned flow in equal Euler steps."""
        if masked is None:
            masked = torch.zeros(len(images), dtype=torch.bool, device=images.device)
        condition, _ = self.encode(images, goal, masked)
        condition = condition.repeat_interleave(paths, dim=0)
        x = torch.randn(len(condition), self.horizon, 2, device=images.device) if noise is None else noise.flatten(0, 1)
        for i in range(self.sample_steps):
            t = torch.full((len(x),), i / self.sample_steps, device=x.device)
            x = x + self.generator(x, t, condition).float() / self.sample_steps
        return (x * self.step_half + self.step_centre).cumsum(dim=1).unflatten(0, (len(images), paths))
