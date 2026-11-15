import argparse
import json
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw


ORBIUM_RLE = (
    "7.MD6.qL$6.pKqEqFURpApBRAqQ$5.VqTrSsBrOpXpWpTpWpUpCrQ$4.CQrQsTsWsApITNPpGqGvL$"
    "3.IpIpWrOsGsBqXpJ4.LsFrL$A.DpKpSpJpDqOqUqSqE5.ExD$qL.pBpTT2.qCrGrVrWqM5.sTpP$"
    ".pGpWpD3.qUsMtItQtJ6.tL$.uFqGH3.pXtOuR2vFsK5.sM$.tUqL4.GuNwAwVxBwNpC4.qXpA$"
    "2.uH5.vBxGyEyMyHtW4.qIpL$2.wV5.tIyG3yOxQqW2.FqHpJ$2.tUS4.rM2yOyJyOyHtVpPMpFqNV$"
    "2.HsR4.pUxAyOxLxDxEuVrMqBqGqKJ$3.sLpE3.pEuNxHwRwGvUuLsHrCqTpR$"
    "3.TrMS2.pFsLvDvPvEuPtNsGrGqIP$4.pRqRpNpFpTrNtGtVtStGsMrNqNpF$"
    "5.pMqKqLqRrIsCsLsIrTrFqJpHE$6.RpSqJqPqVqWqRqKpRXE$8.OpBpIpJpFTK!"
)


def value(token):
    if token == ".":
        return 0
    if len(token) == 1:
        return ord(token) - ord("A") + 1
    return (ord(token[0]) - ord("p")) * 24 + ord(token[1]) - ord("A") + 25


def orbium():
    rows, row, count = [], [], ""
    index = 0
    while index < len(ORBIUM_RLE):
        char = ORBIUM_RLE[index]
        if char.isdigit():
            count += char
        elif char in "$!":
            rows.append(row)
            row, count = [], ""
        else:
            token = char
            if char >= "p":
                index += 1
                token += ORBIUM_RLE[index]
            row.extend([value(token) / 255] * int(count or 1))
            count = ""
        index += 1
    width = max(map(len, rows))
    return np.array([row + [0] * (width - len(row)) for row in rows], dtype=np.float64)


KERNELS = ((0.42, 0.11, 0.50), (0.70, 0.12, 0.35), (0.92, 0.07, 0.15))


def kernel(size, radius):
    axis = np.arange(size) - size // 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    distance = np.hypot(x, y) / radius
    result = np.zeros((size, size))
    for center, width, weight in KERNELS:
        ring = np.abs((distance - center) / width)
        mask = ring < 1
        result[mask] += weight * np.exp(4 - 1 / (1 - ring[mask] ** 2))
    result /= result.sum()
    return np.fft.fft2(np.fft.ifftshift(result))


def place(state, cells, center, turns=0):
    cells = np.rot90(cells, turns)
    top = center[0] - cells.shape[0] // 2
    left = center[1] - cells.shape[1] // 2
    state[top:top + cells.shape[0], left:left + cells.shape[1]] = cells


def start(size, starter, population, rng):
    state = np.zeros((size, size), dtype=np.float64)
    seed = orbium()
    if starter == "orbium":
        place(state, seed, (size // 2, size // 2))
    else:
        margin = max(seed.shape) // 2 + 2
        centers = rng.integers(margin, size - margin, size=(population, 2))
        for center, turns in zip(centers, rng.integers(0, 4, population)):
            place(state, seed, center, turns)
    return state


def simulate(size, frames, starter, population, rng, radius=13, mu=0.15, sigma=0.017, dt=0.1):
    state = start(size, starter, population, rng)
    kernel_fft = kernel(size, radius)
    for _ in range(frames):
        yield state
        potential = np.fft.ifft2(np.fft.fft2(state) * kernel_fft).real
        growth = 2 * np.exp(-((potential - mu) ** 2) / (2 * sigma ** 2)) - 1
        state = np.clip(state + dt * growth, 0, 1)


def blobs(frame, threshold=0.1):
    mask = frame >= threshold
    seen = np.zeros(mask.shape, dtype=bool)
    count = 0
    for y, x in zip(*np.where(mask & ~seen)):
        if seen[y, x]:
            continue
        count += 1
        stack = [(y, x)]
        seen[y, x] = True
        while stack:
            row, col = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = row + dy, col + dx
                    if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
    return count


def render(frame, index, population):
    value = np.uint8(np.clip(frame, 0, 1) * 255)
    image = Image.fromarray(np.stack((value // 3, value, value), axis=-1))
    count = blobs(frame) if index % 30 == 0 else "-"
    ImageDraw.Draw(image).text((4, 4), f"frame {index}  seeds {population}  blobs {count}  mass {frame.sum():.1f}", fill="white")
    return np.asarray(image)


def main():
    parser = argparse.ArgumentParser(description="Generate a multi-kernel Lenia population video.")
    parser.add_argument("--starter", choices=("orbium", "colony"), default="colony")
    parser.add_argument("--output")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--population", type=int, default=12)
    args = parser.parse_args()
    if args.size < 32 or args.frames < 1 or args.fps < 1 or args.population < 1:
        parser.error("size must be at least 32; frames, fps, and population must be positive")

    output = Path(args.output or f"output/{args.starter}.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    with imageio.get_writer(output, fps=args.fps) as video:
        for index, frame in enumerate(simulate(args.size, args.frames, args.starter, args.population, rng)):
            video.append_data(render(frame, index, args.population))
    metadata = {
        "starter": args.starter,
        "random_seed": args.seed,
        "frames": args.frames,
        "size": args.size,
        "fps": args.fps,
        "population": args.population,
        "kernel": "three-ring bump",
        "kernels": KERNELS,
        "radius": 13,
        "mu": 0.15,
        "sigma": 0.017,
        "dt": 0.1,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
