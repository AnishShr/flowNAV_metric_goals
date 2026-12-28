"""Metric-goal labels from a trajectory's own future poses. NumPy only."""
import zlib

import numpy as np


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def to_local(points, position, yaw):
    """World (x, y) -> robot frame at (position, yaw): x forward, y left, metres."""
    d = np.asarray(points) - position
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)


def fix_right_turns(position, yaw):
    """Repair GoStanford's positions.

    A step made while turning by d points along yaw + d/2. In this dataset it points along yaw + |d|/2, which is
    wrong for right turns (d < 0). Those steps are rotated by d, and the path is summed up again.
    """
    steps, turn = np.diff(position, axis=0), wrap(np.diff(yaw))
    turn = np.minimum(turn, 0)
    c, s = np.cos(turn), np.sin(turn)
    steps = np.stack([c * steps[:, 0] - s * steps[:, 1], s * steps[:, 0] + c * steps[:, 1]], axis=1)
    return np.vstack([position[:1], position[0] + np.cumsum(steps, axis=0)])


def forward_segments(position, yaw):
    """(start, end) of the stretches driven forward, end exclusive. Cuts where the robot stops or reverses, as NoMaD."""
    steps = np.diff(position, axis=0)
    forward = steps[:, 0] * np.cos(yaw[:-1]) + steps[:, 1] * np.sin(yaw[:-1]) >= 1e-5
    edges = np.flatnonzero(np.diff(np.concatenate([[0], forward.astype(int), [0]])))
    return [(int(a), int(b) + 1) for a, b in zip(edges[::2], edges[1::2])]


def step_lengths(position):
    return np.linalg.norm(np.diff(position, axis=0), axis=1)


def moving_step(position):
    """Median step while driving; standing still would drag the plain median to 0."""
    steps = step_lengths(position)
    steps = steps[steps > 0.02]
    return float(np.median(steps)) if len(steps) else 0.0


def find_jumps(position, factor):
    """Indices i where the step i -> i+1 is a pose jump."""
    typical = moving_step(position)
    return np.flatnonzero(step_lengths(position) > factor * typical) if typical else np.array([], int)


def relabel(name, position, yaw, cfg):
    """All samples of one trajectory. Each goal is a real future pose t + k*spacing of the same trajectory.

    Returns arrays with one row per sample (metres and radians, robot frame at t):
      t, goal_t   frame numbers          k          waypoint steps to the goal
      goal        (N, 2) metric goal     goal_yaw   heading at the goal relative to now
      waypoints   (N, len_traj_pred, 2)  future path, held at the goal once it is reached
    """
    position = np.asarray(position, float)[:, :2]
    yaw = np.asarray(yaw, float).reshape(-1)
    length = len(position) - cfg["end_slack"]
    if length < 2:
        return None
    position, yaw = position[:length], yaw[:length]
    s, horizon = cfg["waypoint_spacing"], cfg["len_traj_pred"]
    rng = np.random.default_rng([cfg["seed"], zlib.crc32(name.encode())])   # same labels on every run
    rows = {key: [] for key in ("t", "goal_t", "k", "goal", "goal_yaw", "waypoints")}

    # Cut at pose jumps: neither the past frames nor the goal may lie across one.
    cuts = [0, *(find_jumps(position, cfg["jump_factor"]) + 1), len(position)]
    for start, end in zip(cuts[:-1], cuts[1:]):
        for t in range(start + cfg["context_size"] * s, end):
            future = np.arange(t + s, end, s)
            if len(future) == 0:
                continue
            dist = np.linalg.norm(position[future] - position[t], axis=1)
            reach = min(cfg["max_goal_m"], dist.max())
            if reach < cfg["min_goal_m"]:
                continue                                   # the robot never gets min_goal_m away
            for _ in range(cfg["goals_per_frame"]):
                target = np.exp(rng.uniform(np.log(cfg["min_goal_m"]), np.log(reach)))
                k = int(np.argmax(dist >= target)) + 1     # first step at least `target` away
                goal_t = t + k * s
                # Before the goal: the recorded path. After it: stay there.
                # A goal inside the horizon also means the window never runs past the segment.
                steps = t + s * np.minimum(np.arange(1, horizon + 1), k)
                rows["t"].append(t)
                rows["goal_t"].append(goal_t)
                rows["k"].append(k)
                rows["goal"].append(to_local(position[goal_t], position[t], yaw[t]))
                rows["goal_yaw"].append(wrap(yaw[goal_t] - yaw[t]))
                rows["waypoints"].append(to_local(position[steps], position[t], yaw[t]))
    if not rows["t"]:
        return None
    return {key: np.array(value) for key, value in rows.items()}


def heading_error(position, yaw):
    """Direction of motion minus yaw for each real step (radians): ~0 driving forward, ~pi reversing."""
    position = np.asarray(position, float)[:, :2]
    yaw = np.asarray(yaw, float).reshape(-1)
    d = np.diff(position, axis=0)
    moving = np.linalg.norm(d, axis=1) > max(0.02, 0.5 * moving_step(position))
    return wrap(np.arctan2(d[:, 1], d[:, 0]) - yaw[:-1])[moving]
