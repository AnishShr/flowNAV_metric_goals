"""TartanDrive 1.0 from its copy on HuggingFace: 615 ROS 1 bags, 2.7 TB, mostly stereo point clouds, height maps and the
other cameras (it has no lidar).

fetch reads each bag over HTTP in two passes. In these bags every colour image ends a chunk of its own (uncompressed),
after a few kB of small messages. Pass 1 reads only those first kB of every image chunk: the odometry in them and the
image's stamp. The frames to keep are chosen from these (as process does), and pass 2 reads only their images, about 1 in
6. raw/<folder>/<bag>.zip then holds frames.npy (the stamp of every image, ns), the kept images, shrunk, as <stamp>.jpg,
and odometry.npy (stamp, x, y, yaw). Changing the spacing, the gap or the yaw offset therefore means fetching again.
process interpolates a pose for every image, keeps a frame every metric_waypoint_spacing metres driven, cuts where the
vehicle stops or reverses, and writes the trajectories like every other dataset.
"""
import http.client
import io
import json
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
from PIL import Image
from tqdm import tqdm

import labels as L

MAGIC = b"#ROSBAG V2.0\n"


class RemoteFile:
    """Byte ranges of a file behind a redirecting URL, on one connection that is kept open."""

    def __init__(self, url, retries=10, wait=10):
        self.url, self.retries, self.wait = url, retries, wait
        self.connection, self.size, self.read_bytes = None, None, 0

    def resolve(self):
        self.close()
        request = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            self.target = urllib.parse.urlsplit(response.geturl())       # the signed CDN address, valid for an hour
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        self.resolved = time.monotonic()
        self.connection = http.client.HTTPSConnection(self.target.netloc, timeout=60)

    def read(self, start, end):
        """Bytes [start, end)."""
        for attempt in range(self.retries + 1):
            try:
                if self.connection is None or time.monotonic() - self.resolved > 1800:
                    self.resolve()
                self.connection.request("GET", f"{self.target.path}?{self.target.query}",
                                        headers={"Range": f"bytes={start}-{end - 1}"})
                response = self.connection.getresponse()
                data = response.read()
                if response.status != 206 or len(data) != end - start:
                    raise ConnectionError(f"HTTP {response.status}, {len(data)} of {end - start} bytes")
                self.read_bytes += len(data)
                return data
            except (OSError, http.client.HTTPException) as error:
                if self.connection is not None:
                    self.connection.close()
                self.connection = None
                if attempt == self.retries:
                    raise
                tqdm.write(f"  {self.url.rsplit('/', 1)[-1]}: {error}; again in {self.wait} s")
                time.sleep(self.wait)

    def close(self):
        if self.connection is not None:
            self.connection.close()
        self.connection = None


def records(buffer, offset=0, end=None):
    """(header fields, data) of each record of a ROS 1 bag in buffer[offset:end]."""
    end = len(buffer) if end is None else end
    view = memoryview(buffer)
    while offset < end:
        size = int.from_bytes(view[offset:offset + 4], "little")
        fields, at, offset = {}, offset + 4, offset + 4 + size
        while at < offset:
            length = int.from_bytes(view[at:at + 4], "little")
            key, value = bytes(view[at + 4:at + 4 + length]).split(b"=", 1)
            fields[key.decode()] = value
            at += 4 + length
        size = int.from_bytes(view[offset:offset + 4], "little")
        yield fields, view[offset + 4:offset + 4 + size]
        offset += 4 + size


def number(value):
    return int.from_bytes(value, "little")


def stamp(value):
    return number(value[:4]) * 1_000_000_000 + number(value[4:8])


def bag_index(remote):
    """{connection id: (topic, message type)}, and the chunks as (start, end, {connection id: messages})."""
    head = remote.read(0, 8192)
    if not head.startswith(MAGIC):
        raise ValueError("not a ROS 1 bag (v2.0)")
    fields, _ = next(records(head, len(MAGIC)))
    index_pos = number(fields["index_pos"])
    if index_pos == 0:
        raise ValueError("the bag has no index (it was not closed properly)")
    connections, chunks = {}, []
    for fields, data in records(remote.read(index_pos, remote.size)):
        if fields["op"] == b"\x07":
            header = dict(header_fields(data))
            connections[number(fields["conn"])] = (fields["topic"].decode(), header[b"type"].decode())
        elif fields["op"] == b"\x06":
            counts = {number(data[i:i + 4]): number(data[i + 4:i + 8]) for i in range(0, len(data), 8)}
            chunks.append([number(fields["chunk_pos"]), counts])
    chunks.sort(key=lambda chunk: chunk[0])
    ends = [chunk[0] for chunk in chunks[1:]] + [index_pos]    # a chunk and its index records run to the next chunk
    return connections, [(start, end, counts) for (start, counts), end in zip(chunks, ends)]


def header_fields(data):
    """(name, value) of every field of a record header."""
    at = 0
    while at < len(data):
        length = number(data[at:at + 4])
        yield bytes(data[at + 4:at + 4 + length]).split(b"=", 1)
        at += 4 + length


class Chunk:
    """Bytes of one chunk record, read on demand: a window of scan_bytes at a time, never more than the chunk."""

    def __init__(self, remote, start, end, window):
        self.remote, self.end, self.window = remote, end, window
        self.at, self.buffer = start, b""

    def get(self, a, b):
        if not (self.at <= a and b <= self.at + len(self.buffer)):
            self.at, self.buffer = a, self.remote.read(a, min(self.end, max(b, a + self.window)))
        return self.buffer[a - self.at:b - self.at]


def scan_chunk(remote, start, end, counts, image_ids, odom_ids, window):
    """Pass 1 for one chunk: ([(image stamp ns, data start, data end)], [raw odometry]). Reads from the chunk's start and
    skips the image data, until it has as many images and odometry messages as the bag's index lists for the chunk."""
    chunk = Chunk(remote, start, end, window)
    size = number(chunk.get(start, start + 4))
    fields = dict(header_fields(chunk.get(start + 4, start + 4 + size)))
    if fields[b"op"] != b"\x05":
        raise ValueError("expected a chunk record")
    if fields[b"compression"] != b"none":
        raise ValueError(f"compressed chunk ({fields[b'compression'].decode()}): not supported")
    at = start + 4 + size
    body_end = at + 4 + number(chunk.get(at, at + 4))
    at += 4
    images, odometry = [], []
    want_images = sum(counts.get(i, 0) for i in image_ids)
    want_odometry = sum(counts.get(i, 0) for i in odom_ids)
    while at < body_end and (len(images) < want_images or len(odometry) < want_odometry):
        size = number(chunk.get(at, at + 4))
        fields = dict(header_fields(chunk.get(at + 4, at + 4 + size)))
        data = at + 4 + size + 4
        data_end = data + number(chunk.get(data - 4, data))
        if fields[b"op"] == b"\x02":
            conn = number(fields[b"conn"])
            if conn in image_ids:                          # header: seq (4 bytes), then the stamp
                images.append((stamp(chunk.get(data + 4, data + 12)), data, data_end))
            elif conn in odom_ids:
                odometry.append(bytes(chunk.get(data, data_end)))
        at = data_end
    return images, odometry


def bag_list(cfg):
    """(repository, path, size) of every bag, in the order of the repositories."""
    bags = []
    for repo in cfg["repos"]:
        with urllib.request.urlopen(cfg["listing"].format(repo=repo), timeout=60) as response:
            items = json.load(response)
        bags += sorted((repo, item["path"], item["size"]) for item in items
                       if item["type"] == "file" and item["path"].endswith(".bag"))
    return bags


def fetch_bag(job):
    """One bag -> raw/<folder>/<bag>.zip. Returns (bytes read, bag size, images, images kept, problem or None, note or
    None). A network problem is a problem: run fetch again. A bag that can never give data gets an empty zip and a note."""
    from rosbags.typesys import Stores, get_typestore
    cfg, repo, path, target = job
    store = get_typestore(Stores.ROS1_NOETIC)
    remote = RemoteFile(cfg["file_url"].format(repo=repo, path=path))
    images, keep, poses = [], {}, []
    try:
        remote.resolve()
        connections, chunks = bag_index(remote)
        image_ids = {i for i, (topic, _) in connections.items() if topic == cfg["image_topic"]}
        odom_ids = {i for i, (topic, _) in connections.items() if topic == cfg["odom_topic"]}
        if not image_ids or not odom_ids:
            raise ValueError(f"no {cfg['image_topic']} or {cfg['odom_topic']}")
        for start, end, counts in chunks:                  # pass 1: stamps and odometry
            if image_ids & set(counts):
                found, raws = scan_chunk(remote, start, end, counts, image_ids, odom_ids, cfg["scan_bytes"])
                images += found
                for raw in raws:
                    msg = store.deserialize_ros1(raw, "nav_msgs/msg/Odometry")
                    p, q = msg.pose.pose.position, msg.pose.pose.orientation
                    poses.append((msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9, p.x, p.y,
                                  np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))))
        images.sort()
        poses = np.array(sorted(set(poses)), float).reshape(-1, 4)
        stamps = np.array([t for t, _, _ in images], np.int64)
        for picks, *_ in drives(stamps, poses, cfg):       # pass 2: only the images of the frames kept
            for i in picks:
                t, start, end = images[i]
                msg = store.deserialize_ros1(remote.read(start, end), "sensor_msgs/msg/Image")
                if msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec != t:
                    raise ValueError(f"image at byte {start}: its stamp differs from pass 1")
                keep[t] = shrink(msg, cfg)
    except (OSError, http.client.HTTPException) as error:  # a lost server must not stop the other bags
        return remote.read_bytes, remote.size or 0, 0, 0, f"{path}: {error}", None
    except Exception as error:                             # a bag that is not as expected: kept empty
        images, keep, poses, note = [], {}, np.zeros((0, 4)), f"{path}: {error}"
    else:
        note = None
    finally:
        remote.close()
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as z:
        for t, jpeg in sorted(keep.items()):
            z.writestr(f"{t}.jpg", jpeg)
        for name, array in (("frames.npy", np.array([t for t, _, _ in images], np.int64)), ("odometry.npy", poses)):
            buffer = io.BytesIO()
            np.save(buffer, array)
            z.writestr(name, buffer.getvalue())
    part.rename(target)
    return remote.read_bytes, remote.size or 0, len(images), len(keep), None, note


def shrink(msg, cfg):
    channels = {"bgr8": (3, "BGR"), "rgb8": (3, "RGB")}
    if msg.encoding not in channels:
        raise ValueError(f"image encoding {msg.encoding}: not supported")
    pixels = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    pixels = pixels.reshape(msg.height, msg.width, 3)
    if channels[msg.encoding][1] == "BGR":
        pixels = pixels[..., ::-1]
    image = Image.fromarray(np.ascontiguousarray(pixels))
    width = cfg["image_width"]
    image = image.resize((width, round(msg.height * width / msg.width)), Image.BILINEAR)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=cfg["jpeg_quality"])
    return out.getvalue()


def fetch(ds, args):
    listed = bag_list(ds.cfg)
    bags = [bag for bag in listed if bag[1] not in ds.cfg["skip_bags"]]
    for bag in listed:
        if bag[1] in ds.cfg["skip_bags"]:
            print(f"  left out (skip_bags): {bag[1]}")
    if ds.cfg["num_bags"] >= 0:
        bags = bags[:ds.cfg["num_bags"]]
    jobs = [(ds.cfg, repo, path, ds.raw / path.replace(".bag", ".zip")) for repo, path, _ in bags]
    todo = [job for job in jobs if not job[3].exists()]
    print(f"{', '.join(ds.cfg['repos'])}\n  -> {ds.raw}, {len(jobs)} bags ({sum(b[2] for b in bags) / 1e9:.0f} GB, "
          f"only odometry, image stamps and the images kept are read), {len(jobs) - len(todo)} already there")
    if args.dry_run or not todo:
        return
    read = size = count = kept = 0
    problems = []
    with (ThreadPoolExecutor(ds.cfg["parallel"]) as pool,
          tqdm(total=len(todo), desc="fetch", unit="bag", mininterval=1) as bar):
        for got, total, images, chosen, problem, note in pool.map(fetch_bag, todo):
            read, size, count, kept = read + got, size + total, count + images, kept + chosen
            if problem:
                problems.append(problem)
                tqdm.write(f"  failed {problem}")
            if note:
                tqdm.write(f"  no data from {note}")
            bar.set_postfix_str(f"{read / 1e9:.1f} of {size / 1e9:.0f} GB read", refresh=False)
            bar.update()
    print(f"{len(todo) - len(problems)} bags, {count} images, {kept} kept; read {read / 1e9:.1f} GB of {size / 1e9:.1f} GB")
    if problems:
        raise SystemExit(f"{len(problems)} bags failed (listed above); run fetch again, finished bags are kept")


def drives(stamps, odometry, cfg):
    """The frames kept, per drive: (their indices in stamps, position, yaw, time). A frame every metric_waypoint_spacing
    metres driven; an image without odometry within max_pose_gap_s on both sides cuts the drive."""
    image_t = stamps / 1e9
    if len(odometry) < 2 or len(image_t) < 2:
        return
    pose_t = odometry[:, 0]
    after = np.searchsorted(pose_t, image_t)
    inside = (after > 0) & (after < len(pose_t))
    after = after.clip(1, len(pose_t) - 1)
    gap = cfg["max_pose_gap_s"]
    ok = inside & (image_t - pose_t[after - 1] <= gap) & (pose_t[after] - image_t <= gap)
    yaw_odom = np.unwrap(odometry[:, 3])
    # a dropped image cuts the drive: frames on both sides of a hole would be further apart than the spacing
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    for first, last in zip(edges[::2], edges[1::2]):
        t = image_t[first:last]
        position = np.stack([np.interp(t, pose_t, odometry[:, i]) for i in (1, 2)], axis=1)
        yaw = np.interp(t, pose_t, yaw_odom) + np.radians(cfg["yaw_offset_deg"])
        # a frame every metric_waypoint_spacing metres driven, so the spacing holds at every speed
        along = np.concatenate([[0.0], np.cumsum(L.step_lengths(position))])
        targets = np.arange(0.0, along[-1], cfg["metric_waypoint_spacing"])
        pick = np.unique(np.abs(along[None, :] - targets[:, None]).argmin(axis=1))
        if len(pick) >= 2:
            yield first + pick, position[pick], np.angle(np.exp(1j * yaw[pick])), t[pick]


def process_bag(job):
    """raw/<folder>/<bag>.zip -> its forward trajectories. Returns (kept frames, images, trajectories, problem)."""
    from metric_goals import write_trajectory
    cfg, path, out_root = job
    with zipfile.ZipFile(path) as z:
        odometry = np.load(io.BytesIO(z.read("odometry.npy")))
        stamps = np.load(io.BytesIO(z.read("frames.npy")))
        if len(odometry) < 2 or len(stamps) < 2:
            return 0, len(stamps), 0, f"{path.name}: no images or no odometry"
        trajectories = kept = 0
        for picks, position, yaw, t in drives(stamps, odometry, cfg):
            for a, b in L.forward_segments(position, yaw):
                write_trajectory(out_root / f"{path.stem}_{trajectories}",
                                 (z.read(f"{stamps[i]}.jpg") for i in picks[a:b]),
                                 {"position": position[a:b], "yaw": yaw[a:b], "time": t[a:b]})
                trajectories, kept = trajectories + 1, kept + b - a
    return kept, len(stamps), trajectories, None


def process(ds):
    bags = sorted(p for p in ds.raw.glob("*/*.zip") if f"{p.parent.name}/{p.stem}.bag" not in ds.cfg["skip_bags"])
    if not bags:
        raise SystemExit(f"no bags in {ds.raw}: run `fetch {ds.name}` first")
    done = ds.processed / ".bags"                          # one empty file per finished bag
    jobs = [(ds.cfg, path, ds.processed) for path in bags if not (done / path.stem).exists()]
    with Pool(ds.cfg["parallel"]) as pool:
        results = list(tqdm(pool.imap(process_bag, jobs), total=len(jobs), desc="process", unit="bag", mininterval=1))
    done.mkdir(parents=True, exist_ok=True)
    for (_, path, _), (*_, problem) in zip(jobs, results):
        if problem:
            print(f"  skipped {problem}")
        else:
            (done / path.stem).touch()
    kept, images, count = (sum(r[i] for r in results) for i in range(3))
    print(f"{len(jobs)} bags ({len(bags) - len(jobs)} were done): {count} forward trajectories, "
          f"{kept} frames kept of {images} images -> {ds.processed}")
