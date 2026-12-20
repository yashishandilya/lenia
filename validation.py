import argparse
import json
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw

from aqua_demo import P, fft_kernels, start, step
from generate import blobs


MIX = (("lag", 15), ("emergence", 15), ("expansion", 20), ("merge", 20), ("mature", 15), ("collapse", 15))


def place(a, unit, center, turns):
    unit = np.rot90(unit, turns, axes=(0, 1))
    h, w = unit.shape[:2]
    y, x = center[0] - h // 2, center[1] - w // 2
    a[y:y + h, x:x + w] = np.maximum(a[y:y + h, x:x + w], unit)


def scene(name, seed, size):
    rng = np.random.default_rng(seed)
    unit = start(size)
    h, w = np.ptp(np.where(unit.sum(2) > 0)[0]) + 1, np.ptp(np.where(unit.sum(2) > 0)[1]) + 1
    crop = unit[size // 2 - h // 2:size // 2 - h // 2 + h, size // 2 - w // 2:size // 2 - w // 2 + w]
    a = np.zeros_like(unit)
    count = {"lag": 1, "emergence": 1, "expansion": int(rng.integers(1, 5)), "merge": int(rng.integers(2, 6)), "mature": int(rng.integers(4, 9)), "collapse": int(rng.integers(2, 5))}[name]
    radius = {"lag": 20, "emergence": 25, "expansion": 65, "merge": 30, "mature": 48, "collapse": 40}[name]
    centers, rotations = [], []
    for i in range(count):
        angle = 2 * np.pi * i / count + rng.uniform(-.25, .25)
        center = (size // 2 + int(np.sin(angle) * radius), size // 2 + int(np.cos(angle) * radius))
        turns = int(rng.integers(4))
        centers.append(center)
        rotations.append(turns * 90)
        if name != "lag": place(a, crop, center, turns)
    events = {"inoculation": int(rng.integers(45, 91)) if name == "lag" else 0,
              "collapse": int(rng.integers(170, 231)) if name == "collapse" else None}
    return a, crop, centers, rotations, events, 120 if name == "mature" else 0


def plate(a, index, seed):
    size = a.shape[0]
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[:size, :size]
    d = np.hypot(y - size / 2, x - size / 2) / (size / 2)
    base = np.full((size, size, 3), 238, dtype=np.float64)
    base += rng.normal(0, 1.5, base.shape)
    base[d > .93] = 30
    base[(d > .87) & (d <= .93)] = 185
    density = a.mean(2) * (d < .87)
    base[:, :, 0] -= density * 120
    base[:, :, 1] -= density * 160
    base[:, :, 2] -= density * 135
    image = Image.fromarray(np.uint8(np.clip(base, 0, 255)))
    ImageDraw.Draw(image).text((5, 5), f"frame {index}", fill="white")
    return np.asarray(image), density


def make_video(root, name, seed, frames=300, size=256, fps=30):
    state, unit, centers, rotations, events, warmup = scene(name, seed, size)
    kernels = fft_kernels(size)
    for _ in range(warmup): state = step(state, kernels)
    path = root / "videos" / f"{seed:03d}_{name}.mp4"
    stats = []
    with imageio.get_writer(path, fps=fps) as video:
        for frame in range(frames):
            if name == "lag" and frame == events["inoculation"]:
                place(state, unit, centers[0], rotations[0] // 90)
            image, density = plate(state, frame, seed)
            mask = density > .08
            stats.append({"frame": frame, "mass": round(float(state.sum()), 3), "area": int(mask.sum()), "colonies": blobs(density, .08)})
            video.append_data(image)
            for _ in range(5):
                state = step(state, kernels)
                if events["collapse"] is not None and frame >= events["collapse"]: state *= .97
    data = {"id": seed, "scene": name, "seed": seed, "positions": centers, "rotations": rotations,
            "events": events, "warmup_steps": warmup, "frames": frames, "fps": fps, "size": size, "steps_per_frame": 5,
            "rule": "Aquarium", "measurements": stats}
    (root / "metadata" / f"{seed:03d}_{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    return {"id": seed, "scene": name, "video": str(path.name), "metadata": f"{seed:03d}_{name}.json"}


def main():
    parser = argparse.ArgumentParser(description="Generate 100 Lenia Petri-dish validation videos.")
    parser.add_argument("--output", default="output/validation_100")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    root = Path(args.output)
    (root / "videos").mkdir(parents=True, exist_ok=True)
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    jobs = [scene for scene, count in MIX for _ in range(count)][:args.limit]
    manifest = [make_video(root, scene, seed, args.frames, args.size, args.fps) for seed, scene in enumerate(jobs)]
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__": main()
