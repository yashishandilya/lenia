import argparse
import base64
import json
import zlib
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw


DATA = "eJy1V8tu5DYQ/JVAZ4Hg+zGfEezNmIPXGCRBbB/s5BAs9t8XXWRTFEVKCZD1wGPani41q4vVzW/L+/PbY7ktXx6fn4/X1+e//vj77Zff/vl4fv9c1uXX5ab0unxZbnpd/nx8vD9eP5fb07flRS43uS4vCj/elpsUOuh1+aSVdMmty++0VCauywetklqXr8vtSd2/r8N4Y1OJVy5yvOVwry/C68ON0SVYR1uiXQlepdCuIqiMoAqCUrZuQEfGcJ43EDKIFDKa/deqZpjWBsYMIRRMVxDDYU9dtN6ijeVdea1LfOSEunxsk4/OiJoRFQN6xekYzif5Pp8u2lIVcolUqiwrrpG7jLee40MyzEZlOMRJjZkPo5kPZSVXyFiuckhMSFJ+97UeIGtKgVOSqarW1pSKcKQI7ljkqlx6cGGVVJLLFLoqn2alujJVomWssiEF5LMQJzxzQlZtdZKKww3vqW6qy2eXke6kSDhFyNFz6aliWYqblO/r8vJ4hU88Pcn15CWkPf7xvo6ChE2rEiXK5N/Lm44r7aT84woICPRhG1YpDDmCIwBHK+MYT+s5kFD0MaNpRSCeQhOtNOXjaeVoFWPOWST6bOSPWkSmWZZCE7y3tPIcTEwJTW8pALT9Lk8P2AKRo/QE2lASETCUYEBOR8AOHPlQFib0uDkxpTKtwHT8llQDEtPJE2KlRYYO3xK+Nzux4HlC4XchC1uT3AnUEY3adMgAMb6WvdeImUH6qjzfkyxsYUmoeFC6sFCbZo1E3aKCgkGeJwcn7926jV4pfN2QTBtQo+cchH3TtwK1e4kZ1HTL27eJoiAk0TZNMhcpHN4iC4soSn7AIIRqPZ+62OokQb8UKv1BbMRNPhTgGNEAO1HX/tFZZEDuhWx2uqiahzbTTAw4puQHU7Ogh2Uyz16Dsyq5iFj9l9DLh93XC2f+X55yGZF1B79FXewmvnJ6Lg8CzTrjU1rPGvnEGY6QcBM4qDuzQVN0cZkUHTZynjkW2oNMl0gnCTVHSfnr/WXHoS3Es016NNNwiqdV9X24K876GFQKBzM0J82YLJ+R+UR1tpG9BN4k1QwqWxm1YEZDExqZAE7WSSUzFIaDnF12q6GZwYRmDZftqlj9lKcNzjTnfYwHf7Vtb47jDt68hki0NerZJ20u+/w5TuaHkoLsWWYwaLRKOLr92Wbys02u9Ec0z1DNClMfj0DNiDKZYtV5nyqD076nDGtHfNLlGGT/i7Z3CoY+l1v22E6PPW+Gli3d4+Tl6fcaj548xcOsjY1OevAAr+2Zh36MARnC3OdXiunHLBRnHKHmWSHPIoDdalzORK5lvh3ADzEoR9/OqDRQjjIuI7vvTyaZ0550eDFP6WUkb/HQB/Ji0OsKyfsrFPpwY9AMVtQOU9a7CxH6UcNfuZq42i0o1fHBy5MSyoO7GRjN02QYO2dRbjbfGSgOSuX8tFehw6POuk21EteRYHDbw5SrJogR0kBRcMcADbSbltNDoSCU5nYw2He9bY757OfmKlAwCY3Do/nSQdfna5xNbyyLTi9d6P3+/QfaAQLi"
P = json.loads(zlib.decompress(base64.b64decode(DATA)))


def fft_kernels(size, rule=P):
    y, x = np.ogrid[-size // 2:size - size // 2, -size // 2:size - size // 2]
    d = np.hypot(x, y)
    out = []
    for k in rule["kernels"]:
        u = d * len(k["b"]) / rule["R"] / k["r"]
        ring = np.array(k["b"])[np.minimum(u.astype(int), len(k["b"]) - 1)]
        x = u % 1
        if rule.get("kernel_core") == "bump":
            mask = (x > 0) & (x < 1)
            core = np.zeros_like(x)
            core[mask] = np.exp(4 - 1 / (x[mask] * (1 - x[mask])))
        else:
            core = np.exp(-((x - .5) / .15) ** 2 / 2)
        q = core * ring * (u < len(k["b"]))
        out.append(np.fft.fft2(np.fft.ifftshift(q / q.sum())))
    return np.stack(out, axis=2)


def start(size, rule=P):
    a = np.zeros((size, size, rule.get("channels", len(rule["cells"]))))
    cells = np.array(rule["cells"]).transpose(1, 2, 0)
    h, w = cells.shape[:2]
    a[size // 2 - h // 2:size // 2 - h // 2 + h, size // 2 - w // 2:size // 2 - w // 2 + w] = cells
    return a


def step(a, kernels, rule=P):
    source = [k["c0"] for k in rule["kernels"]]
    target = [k["c1"] for k in rule["kernels"]]
    u = np.fft.ifft2(np.fft.fft2(a, axes=(0, 1))[:, :, source] * kernels, axes=(0, 1)).real
    g = (2 * np.exp(-((u - [k["m"] for k in rule["kernels"]]) / [k["s"] for k in rule["kernels"]]) ** 2 / 2) - 1) * [k["h"] for k in rule["kernels"]]
    change = np.zeros_like(a)
    np.add.at(change, (slice(None), slice(None), target), g)
    if rule.get("update_mode") == "weighted":
        weight = np.zeros(a.shape[2])
        np.add.at(weight, target, [k["h"] for k in rule["kernels"]])
        change /= np.maximum(weight, 1)[None, None]
    return np.clip(a + change / rule["T"], 0, 1)


def frame(a, i, view):
    pixels = a if view == "rgb" else np.repeat(a.mean(2, keepdims=True), 3, 2)
    image = Image.fromarray(np.uint8(pixels * 255))
    ImageDraw.Draw(image).text((4, 4), f"step {i * 5}  mass {a.sum():.1f}", fill="white")
    return np.asarray(image)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="output/aqua.mp4")
    p.add_argument("--frames", type=int, default=300)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--view", choices=("rgb", "mono"), default="rgb")
    args = p.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    a, kernels = start(args.size), fft_kernels(args.size)
    with imageio.get_writer(output, fps=args.fps) as video:
        for i in range(args.frames):
            video.append_data(frame(a, i, args.view))
            for _ in range(5): a = step(a, kernels)
    output.with_suffix(".json").write_text(json.dumps({"name": P["name"], "rule": "Aquarium", "channels": 3, "kernels": P["kernels"], "R": P["R"], "T": P["T"], "frames": args.frames, "steps_per_frame": 5, "size": args.size, "fps": args.fps, "view": args.view}, indent=2) + "\n")


if __name__ == "__main__": main()
