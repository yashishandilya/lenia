import argparse
import copy
import json
from pathlib import Path

import imageio
import numpy as np

from aqua_demo import fft_kernels, start, step
from generate import blobs


def load_rule(path):
    data = json.loads(path.read_text())
    if "parent" not in data:
        return data
    rule = copy.deepcopy(load_rule(path.parent / data["parent"]))
    for change in data["overrides"]:
        rule["kernels"][change["kernel"] - 1][change["field"]] = change["value"]
    return rule


def measure(state):
    density = state.mean(2)
    mask = density > .08
    edge = np.zeros(mask.shape, bool)
    edge[:8] = edge[-8:] = True
    edge[:, :8] = edge[:, -8:] = True
    return {"mass": round(float(state.sum()), 3), "area": int(mask.sum()),
            "components": blobs(density, .08), "edge_mass": round(float(density[edge].sum()), 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", default="catalog.json")
    parser.add_argument("--output", default="population-100/screen-01")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()
    root = Path("population-100")
    rules = root / "rules"
    catalog = json.loads((rules / args.catalog).read_text())
    metadata_dir = Path(args.output) / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    for name in catalog["candidates"]:
        if (metadata_dir / f"{name}.json").exists():
            continue
        path = rules / ("aquarium_base.json" if name == "aquarium_base" else f"{name}.json")
        rule = load_rule(path)
        state, kernels = start(args.size, rule), fft_kernels(args.size, rule)
        run = Path(args.output)
        states = run / "states" / name
        states.mkdir(parents=True, exist_ok=True)
        videos = run / "videos"
        videos.mkdir(parents=True, exist_ok=True)
        stats = []
        with imageio.get_writer(videos / f"{name}.mp4", fps=15) as video:
            for index in range(args.steps + 1):
                if index % 20 == 0:
                    stats.append({"step": index, **measure(state)})
                if index % 100 == 0:
                    np.savez_compressed(states / f"{index:05d}.npz", state=state)
                if index % 10 == 0:
                    video.append_data(np.uint8(np.clip(state, 0, 1) * 255))
                if index < args.steps:
                    state = step(state, kernels, rule)
        metadata = {"rule_id": name, "size": args.size, "steps": args.steps,
                    "measurement_interval": 20, "state_interval": 100,
                    "measurements": stats}
        (metadata_dir / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__": main()
