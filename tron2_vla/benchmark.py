"""Benchmark transport with generated images and no connection to the robot."""

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
from PIL import Image, ImageDraw

from . import protocol as wire, transport


def synthetic_images(seed):
    rng = np.random.default_rng(seed)
    images = {}
    for index, key in enumerate(wire.IMAGE_KEYS):
        canvas = Image.new("RGB", (640, 480), (138, 122, 102))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((20, 70, 600, 405), fill=(185, 156, 121), outline=(123, 100, 82))
        draw.rectangle((350 - 25 * index, 185, 545 - 25 * index, 347), fill=(92, 126, 164))
        draw.ellipse((140 + 25 * index, 185, 265 + 25 * index, 327), fill=(193, 79, 68))
        pixels = np.asarray(canvas).astype(np.int16)
        pixels += rng.normal(0, 22, size=pixels.shape).astype(np.int16)
        images[key] = pixels.clip(0, 255).astype(np.uint8).tobytes()
    return images


def describe(values):
    ranked = sorted(values)
    return {
        "min": ranked[0], "median": statistics.median(ranked),
        "p95": ranked[math.ceil(0.95 * len(ranked)) - 1], "max": ranked[-1],
    }


def measure(state, images, image_format, url, opener):
    start = time.perf_counter()
    payload = transport.build_request(state, images, image_format)
    body = transport.encode_body(payload)
    sent = time.perf_counter()
    result = transport.send_request(url, opener, payload, body)
    finish = time.perf_counter()
    if result["transport"]["request_bytes"] != len(body):
        raise ValueError("Reported request size does not match encoded body")
    return {
        "request_bytes": len(body), "prepare_ms": (sent - start) * 1000,
        "round_trip_ms": (finish - sent) * 1000,
        "body_receive_ms": result["transport"]["body_receive_ms"],
        "inference_ms": result["inference_ms"],
    }, np.asarray(result["actions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=transport.DEFAULT_URL)
    parser.add_argument("--formats", nargs="+", choices=transport.IMAGE_FORMATS,
                        default=transport.IMAGE_FORMATS)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--image-seed", type=int, default=50_123)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1 or len(set(args.formats)) != len(args.formats):
        parser.error("--samples must be positive and formats must be distinct")
    if args.output.exists():
        parser.error("--output must be a new path")
    opener = transport.make_opener(args.url)
    images = synthetic_images(args.image_seed)
    state = [0.0767, 0.2335, 0.0722, -1.5796, 0.2300, -0.0944, 0.0670,
             0.0, -0.2532, 0.0036, -1.5710, -0.2396, 0.0062, 0.0003, 0.94, 0.94]

    warmup = {mode: measure(state, images, mode, args.url, opener)[0] for mode in args.formats}
    rows = {mode: [] for mode in args.formats}
    actions = {mode: [] for mode in args.formats}
    for index in range(args.samples):
        modes = args.formats if index % 2 == 0 else reversed(args.formats)
        for mode in modes:
            row, action = measure(state, images, mode, args.url, opener)
            rows[mode].append(row)
            actions[mode].append(action)
            print(f"{index + 1}/{args.samples} {mode} {row['round_trip_ms']:.0f} ms", flush=True)

    summary = {}
    for mode, series in rows.items():
        repeatable = all(np.array_equal(action, actions[mode][0]) for action in actions[mode])
        summary[mode] = dict(
            count=len(series), request_bytes=series[0]["request_bytes"],
            under_1s=sum(row["round_trip_ms"] < 1000 for row in series),
            actions_repeatable=repeatable,
            **{key: describe([row[key] for row in series])
               for key in ("prepare_ms", "round_trip_ms", "body_receive_ms", "inference_ms")},
        )
        if "rgb8" in actions and repeatable and all(
            np.array_equal(action, actions["rgb8"][0]) for action in actions["rgb8"]
        ):
            difference = np.abs(actions[mode][0] - actions["rgb8"][0])
            arms = difference[:, :len(wire.ARM_JOINTS)]
            claws = difference[:, -2:]
            summary[mode]["difference_from_rgb8"] = dict(
                arm_mean_abs_rad=float(arms.mean()), arm_max_abs_rad=float(arms.max()),
                gripper_mean_abs_fraction=float(claws.mean()), gripper_max_abs_fraction=float(claws.max()),
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    transport.write_json(args.output, dict(warmup=warmup, summary=summary, samples=rows))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
