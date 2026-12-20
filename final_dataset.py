import argparse
import copy
import json
from fractions import Fraction
from pathlib import Path

import imageio
import numpy as np

from aqua_demo import fft_kernels, start, step
from generate import blobs

ROOT = Path("population-100")
RULES = ROOT / "rules"


def load_rule(path):
    rule = json.loads(path.read_text())
    if "parent" not in rule:
        return rule
    base = copy.deepcopy(load_rule(path.parent / rule["parent"]))
    for x in rule["overrides"]:
        base["kernels"][x["kernel"] - 1][x["field"]] = x["value"]
    base.update({k: v for k, v in rule.items() if k not in ("parent", "overrides")})
    return base


def rle(st):
    rows, row, n, last = [], [], "", ""
    for ch in st.rstrip("!") + "$":
        if ch.isdigit(): n += ch
        elif ch in "pqrstuvwxy@": last = ch
        elif ch == "$":
            rows += [row] * int(n or 1); row = []; n = ""; last = ""
        else:
            value = 0 if last + ch in (".", "b") else 255 if last + ch == "o" else ord(ch) - 64 if not last else (ord(last) - 112) * 24 + ord(ch) - 40
            row += [value / 255] * int(n or 1); n = ""; last = ""
    width = max(map(len, rows))
    return [x + [0] * (width - len(x)) for x in rows]


def import_rule(source, index, rule_id, expected):
    text = Path(source).read_text(encoding="utf8")
    dec, pos, entries = json.JSONDecoder(), 0, []
    while pos < len(text):
        while pos < len(text) and text[pos] in ",\n\r ": pos += 1
        if pos >= len(text): break
        item, pos = dec.raw_decode(text, pos)
        if isinstance(item, dict): entries.append(item)
    src = entries[index]
    params = src["params"]
    cells = src["cells"] if isinstance(src["cells"], list) else [src["cells"]]
    channels = max(max(p.get("c", [0, 0])) for p in params) + 1
    if len(cells) == 1: cells *= channels
    rule = {"id": rule_id, "name": src.get("name") or rule_id, "family": "official_lenia_ndk", "source": "https://github.com/Chakazul/Lenia", "expected_behavior": expected, "channels": channels, "R": params[0]["R"], "T": params[0]["T"], "kernel_core": "bump", "update_mode": "weighted", "cells": [rle(x) for x in cells], "kernels": []}
    for p in params:
        c0, c1 = p.get("c", [0, 0])
        rule["kernels"].append({"c0": c0, "c1": c1, "m": p["m"], "s": p["s"], "h": p.get("h", 1), "r": p.get("r", 1), "b": [float(Fraction(x)) for x in p["b"].split(",")]})
    (RULES / f"{rule_id}.json").write_text(json.dumps(rule, indent=2) + "\n")


def normalize():
    for path in RULES.glob("aquarium*.json"):
        data = json.loads(path.read_text())
        data.setdefault("id", path.stem); data.setdefault("family", "aquarium")
        data.setdefault("source", "local discovery"); data.setdefault("expected_behavior", "screen")
        data.setdefault("channels", 3)
        path.write_text(json.dumps(data, indent=2) + "\n")
    import_rule(ROOT / "sources" / "official_213.json", 84, "official_found_94", "active")
    import_rule(ROOT / "sources" / "official_213.json", 83, "official_found_134", "active")
    import_rule(ROOT / "sources" / "official_213.json", 87, "official_found_139", "persistent")


def jobs():
    active = ["aquarium_base", "aquarium_k13_r_102", "aquarium_k13_m_98", "aquarium_k13_m_102", "official_found_94", "official_found_134"]
    persistent = ["aquarium_k12_r_98", "aquarium_k14_m_102", "official_found_139", "aquarium_k15_m_102"]
    failure = ["aquarium_k13_h_102", "aquarium_k13_r_98", "aquarium_k11_m_102", "aquarium_k12_m_102", "aquarium_k10_r_102"]
    variants = ["canonical", "rotation", "reflection", "noise", "close_pair", "far_pair", "sparse_colony", "dense_colony", "rotated_pair", "reflected_colony"]
    out = []
    for group, rules, use in (("active_population", active, variants), ("persistent_control", persistent, ["canonical", "noise", "close_pair", "sparse_colony", "dense_colony"]), ("failure_control", failure, ["canonical", "noise", "close_pair", "dense_colony"])):
        for rule in rules:
            for variant in use:
                out.append({"id": f"{len(out)+1:03d}_{rule}_{variant}", "class": group, "rule_id": rule, "scenario": variant, "seed": len(out)+1000, "manual_label": "pending"})
    return out


def scenario(rule, size, name, seed):
    base = start(size, rule); rng = np.random.default_rng(seed)
    if name == "rotation": base = np.rot90(base)
    if name == "reflection": base = np.fliplr(base)
    if name == "noise": base = np.clip(base + rng.normal(0, .01, base.shape), 0, 1)
    if name in ("close_pair", "far_pair", "rotated_pair", "reflected_colony", "sparse_colony", "dense_colony"):
        base.fill(0); cell = start(size, rule)
        offsets = {"close_pair": [(-18, 0), (18, 0)], "far_pair": [(-45, 0), (45, 0)], "rotated_pair": [(-25, 0), (25, 0)], "sparse_colony": [(-45, -45), (-45, 45), (45, -45), (45, 45)], "dense_colony": [(-24, -24), (-24, 24), (24, -24), (24, 24)], "reflected_colony": [(-35, -35), (-35, 35), (35, -35), (35, 35)]}[name]
        for i, (y, x) in enumerate(offsets):
            item = np.rot90(cell, i) if name == "rotated_pair" else (np.fliplr(cell) if name == "reflected_colony" and i % 2 else cell)
            base = np.roll(base + np.roll(np.roll(item, y, 0), x, 1), 0, (0, 1))
    return np.clip(base, 0, 1)


def measure(a):
    density = a.mean(2); mask = density > .08; edge = np.zeros(mask.shape, bool); edge[:8] = edge[-8:] = edge[:, :8] = edge[:, -8:] = True
    mass = float(density.sum()); edge_mass = float(density[edge].sum()); area = int(mask.sum())
    return {"mass": round(mass, 3), "area": area, "area_fraction": round(area / mask.size, 5), "components": blobs(density, .08), "edge_mass": round(edge_mass, 3), "edge_fraction": round(edge_mass / mass, 5) if mass else 0}


def outcome(stats):
    last = stats[-1]
    if last["mass"] == 0: return "dies"
    if last["area_fraction"] > .75: return "saturates"
    if last["edge_fraction"] > .30: return "fragmentation_boundary"
    return "active"


def run(job, output, size=192, steps=3000):
    root = Path(output); meta = root / "metadata" / f"{job['id']}.json"
    video = root / "videos" / f"{job['id']}.mp4"; state_dir = root / "states" / job["id"]
    if meta.exists() and video.exists() and (state_dir / f"{steps:05d}.npz").exists(): return
    rule = load_rule(RULES / f"{job['rule_id']}.json"); a = scenario(rule, size, job["scenario"], job["seed"]); kernels = fft_kernels(size, rule)
    video.parent.mkdir(parents=True, exist_ok=True); state_dir.mkdir(parents=True, exist_ok=True); meta.parent.mkdir(parents=True, exist_ok=True)
    stats = []
    with imageio.get_writer(video, fps=15) as writer:
        for i in range(steps + 1):
            if i % 10 == 0: writer.append_data(np.uint8(np.clip(a if a.shape[2] == 3 else np.repeat(a, 3, 2), 0, 1) * 255))
            if i % 20 == 0: stats.append({"step": i, **measure(a)})
            if i % 100 == 0: np.savez_compressed(state_dir / f"{i:05d}.npz", state=a)
            if i < steps: a = step(a, kernels, rule)
    (root / "rules").mkdir(exist_ok=True)
    (root / "rules" / f"{job['id']}.json").write_text(json.dumps(rule, indent=2) + "\n")
    data = {**job, "size": size, "steps": steps, "frames": steps // 10, "fps": 15, "sample_every": 10, "outcome": outcome(stats), "measurements": stats}
    meta.write_text(json.dumps(data, indent=2) + "\n")


def review(manifest, output):
    lines = ["# Final 100 review", "", "Set `manual_label` to `replicates`, `persistent_population`, `fragmentation_boundary`, `dies`, or `saturates` after watching the linked video.", "", "| ID | class | rule | scenario | outcome | manual label | video |", "|---|---|---|---|---|---|---|"]
    for job in manifest:
        meta = Path(output) / "metadata" / f"{job['id']}.json"; data = json.loads(meta.read_text()) if meta.exists() else job
        lines.append(f"| {job['id']} | {job['class']} | {job['rule_id']} | {job['scenario']} | {data.get('outcome', 'not_run')} | {data.get('manual_label', 'pending')} | [MP4](videos/{job['id']}.mp4) |")
    Path(output).mkdir(parents=True, exist_ok=True)
    (Path(output) / "REVIEW.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(); p.add_argument("command", choices=("setup", "run", "review", "verify")); p.add_argument("--output", default="population-100/final-100"); p.add_argument("--limit", type=int); p.add_argument("--steps", type=int, default=3000); p.add_argument("--complete", action="store_true"); args = p.parse_args()
    if args.command == "setup":
        normalize(); manifest = jobs(); (ROOT / "final_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n"); review(manifest, args.output); return
    manifest = json.loads((ROOT / "final_manifest.json").read_text())
    if args.command == "run":
        for job in manifest[:args.limit]: run(job, args.output, steps=args.steps)
    elif args.command == "verify":
        assert len(manifest) == len({x['id'] for x in manifest}) == 100
        for job in manifest: assert load_rule(RULES / f"{job['rule_id']}.json")["channels"] > 0
        if args.complete:
            for job in manifest:
                meta = Path(args.output) / "metadata" / f"{job['id']}.json"
                data = json.loads(meta.read_text())
                assert data["manual_label"] != "pending"
                assert (Path(args.output) / "videos" / f"{job['id']}.mp4").exists()
                assert (Path(args.output) / "states" / job["id"] / "03000.npz").exists()
    review(manifest, args.output)


if __name__ == "__main__": main()
