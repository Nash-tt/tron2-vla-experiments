"""TRON2 pi0.5 checkpoint inference and held-out replay on loopback."""

import argparse
import base64
import gzip
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch
import urllib.request
import uuid

from . import protocol as wire

KEYS = wire.IMAGE_KEYS
PROMPT = wire.PROMPT
MAX_BODY = wire.MAX_BODY
INFERENCE_LOCK = threading.Lock()

CAMERA_FEATURES = dict(zip(KEYS, (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
), strict=True))
IMAGE_SHAPE = (480, 640, 3)
MODEL_IMAGE_SHAPE = (224, 224, 3)
DELTA_MASK = (True,) * len(wire.ARM_JOINTS) + (False, False)


def load_policy(checkpoint, tokenizer):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from openpi import transforms
    from openpi.models import model, pi0_config
    from openpi.policies import policy
    from openpi.shared import download, normalize
    from openpi.training.config import ModelTransformFactory

    stats = normalize.load(checkpoint / "assets" / "tron2")
    for name in ("state", "actions"):
        for name_stat in ("mean", "std", "q01", "q99"):
            value = np.asarray(getattr(stats[name], name_stat))
            if value.shape != (wire.DIMENSIONS,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid checkpoint normalization values for {name}/{name_stat}")

    config = pi0_config.Pi0Config(
        pi05=True, action_dim=32, action_horizon=wire.HORIZON, max_token_len=200,
        discrete_state_input=True, paligemma_variant="gemma_2b", action_expert_variant="gemma_300m",
    )
    with patch.object(download, "maybe_download", return_value=tokenizer):
        model_transforms = ModelTransformFactory()(config)
    print("RESTORE_START", checkpoint, jax.devices(), flush=True)
    params = model.restore_params(checkpoint / "params", dtype=jnp.bfloat16)
    jax.block_until_ready(params)
    trained = config.load(params, remove_extra_params=False)

    def trim(data):
        return {**data, "actions": data["actions"][..., :wire.DIMENSIONS]}

    return policy.Policy(
        trained,
        transforms=[transforms.Normalize(stats, use_quantiles=True), *model_transforms.inputs],
        output_transforms=[
            *model_transforms.outputs,
            transforms.Unnormalize(stats, use_quantiles=True),
            transforms.AbsoluteActions(DELTA_MASK),
            trim,
        ],
        sample_kwargs={"num_steps": 10},
    )


def predict(agent, state, images, *, noise=None):
    import numpy as np

    state = np.asarray(state, dtype=np.float32)
    if state.shape != (wire.DIMENSIONS,) or not np.isfinite(state).all():
        raise ValueError("Expected finite 16-dimensional state")
    if set(images) != set(KEYS) or any(
        x.shape not in (IMAGE_SHAPE, MODEL_IMAGE_SHAPE) or x.dtype != np.uint8 for x in images.values()
    ):
        raise ValueError("Expected three named RGB8 images")
    start = time.perf_counter()
    result = agent.infer({
        "state": state,
        "prompt": PROMPT,
        "image": images,
        "image_mask": dict.fromkeys(KEYS, True),
    }, noise=noise)
    elapsed = (time.perf_counter() - start) * 1000
    actions = np.asarray(result["actions"])
    if actions.shape != (wire.HORIZON, wire.DIMENSIONS) or not np.isfinite(actions).all():
        raise RuntimeError("Expected finite 50x16 absolute actions")
    if not np.allclose(result["state"][:wire.DIMENSIONS], state, atol=2e-6, rtol=0):
        raise RuntimeError("Inverse normalization did not recover the input state")
    return actions, elapsed


def process_request(agent, request, noise=None):
    import numpy as np

    if (
        not isinstance(request, dict)
        or request.get("version") != wire.VERSION
        or request.get("model") != wire.MODEL
        or request.get("mode") != "shadow"
        or request.get("prompt") != PROMPT
    ):
        raise ValueError("Unexpected model, protocol, mode, or task")
    request_id = request.get("request_id")
    if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
        raise ValueError("Invalid request ID")
    state = request.get("state")
    if not isinstance(state, list) or not all(type(v) in (int, float) for v in state):
        raise ValueError("Expected a numeric state list")
    encoded = request.get("images")
    if not isinstance(encoded, dict) or set(encoded) != set(KEYS):
        raise ValueError("Expected the three named camera images")
    image_format = request.get("image_format", "rgb8")
    if image_format not in ("rgb8", "rgb224", "jpeg224"):
        raise ValueError("Unsupported image format")
    images = {}
    for key, value in encoded.items():
        if not isinstance(value, str):
            raise ValueError("Expected base64 RGB8")
        raw = base64.b64decode(value, validate=True)
        if image_format in ("rgb8", "rgb224"):
            shape = IMAGE_SHAPE if image_format == "rgb8" else MODEL_IMAGE_SHAPE
            images[key] = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        else:
            from PIL import Image

            try:
                with Image.open(io.BytesIO(raw), formats=("JPEG",)) as image:
                    if image.size != MODEL_IMAGE_SHAPE[:2]:
                        raise ValueError("Expected a 224x224 JPEG")
                    images[key] = np.asarray(image.convert("RGB"))
            except (OSError, Image.DecompressionBombError) as exc:
                raise ValueError("Invalid JPEG image") from exc
    actions, elapsed = predict(agent, state, images, noise=noise)
    return {
        "version": wire.VERSION, "model": wire.MODEL, "request_id": request_id,
        "mode": "shadow", "executable": False, "fps": wire.FPS,
        "action_semantics": "absolute", "action_shape": list(actions.shape),
        "actions": actions.tolist(), "inference_ms": elapsed,
    }


def make_server(agent, port, noise_seed=None):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.upload_timeout = 120
    noise = None
    if noise_seed is not None:
        import numpy as np

        noise = np.random.default_rng(noise_seed).standard_normal((wire.HORIZON, 32)).astype(np.float32)
    server.process = lambda request: process_request(agent, request, noise=noise)
    return server


def frame_at(path, index):
    from fractions import Fraction
    import av

    with av.open(path) as container:
        stream, = container.streams.video
        target = Fraction(index, wire.FPS)
        container.seek(int(target / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.pts * frame.time_base >= target:
                if frame.pts * frame.time_base == target:
                    return frame.to_ndarray(format="rgb24")
                break
    raise ValueError(f"Missing exact video timestamp for {path}: frame {index}")


def http_check(agent, state, images):
    with make_server(agent, 0) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            request = dict(
                version=wire.VERSION, model=wire.MODEL, mode="shadow",
                request_id=uuid.uuid4().hex, prompt=PROMPT, state=state.tolist(),
                images={k: base64.b64encode(data).decode("ascii") for k, data in images.items()},
            )
            body = gzip.compress(json.dumps(request, allow_nan=False).encode(), compresslevel=1)
            post = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/infer", body,
                headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(post, timeout=120) as reply:
                result = json.load(reply)
            assert result["request_id"] == request["request_id"] and result["model"] == wire.MODEL
            assert result["action_shape"] == [wire.HORIZON, wire.DIMENSIONS]
            assert result["executable"] is False and result["fps"] == wire.FPS
            return {"shape": result["action_shape"], "inference_ms": result["inference_ms"]}
        finally:
            server.shutdown()
            worker.join()


def evaluate(agent, dataset, split, checkpoint):
    import numpy as np
    import pyarrow.parquet as pq

    info = json.loads((dataset / "meta/info.json").read_text())
    manifest = json.loads(split.read_text())
    episodes = manifest["validation_episodes"]
    assert len(episodes) == len(set(episodes)) == 12
    assert not set(episodes).intersection(manifest["train_episodes"])
    assert info["fps"] == wire.FPS
    for name in ("observation.state", "action"):
        assert list(wire.STATE_ORDER) == info["features"][name]["names"]
    rng = np.random.default_rng(42)
    rows = []
    repeat_error, transport = None, None
    for episode in episodes:
        coords = dict(episode_index=episode, episode_chunk=episode // info["chunks_size"])
        table = pq.read_table(dataset / info["data_path"].format(**coords), columns=["observation.state", "action"])
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        targets = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        for anchor in (0, len(table) // 2):
            images = {
                key: frame_at(dataset / info["video_path"].format(video_key=feature, **coords), anchor)
                for key, feature in CAMERA_FEATURES.items()
            }
            noise = rng.standard_normal((wire.HORIZON, 32)).astype(np.float32)
            state = states[anchor]
            predictions, elapsed = predict(agent, state, images, noise=noise)
            if not rows:
                again, _ = predict(agent, state, images, noise=noise)
                repeat_error = float(np.max(np.abs(predictions - again)))
                transport = http_check(agent, state, images)
            expected = targets[np.minimum(anchor + np.arange(wire.HORIZON), len(table) - 1)]
            arm = slice(0, len(wire.ARM_JOINTS))
            error = np.abs(predictions - expected)
            hold_error = np.abs(state - expected)
            rows.append(dict(
                episode=episode, frame=anchor, inference_ms=elapsed,
                arm_mae_first5_rad=float(error[:5, arm].mean()),
                arm_mae_all50_rad=float(error[:, arm].mean()),
                hold_arm_mae_first5_rad=float(hold_error[:5, arm].mean()),
                hold_arm_mae_all50_rad=float(hold_error[:, arm].mean()),
                gripper_mae_all50=float(error[:, -2:].mean()),
                gripper_outside_unit_interval=int(np.sum((predictions[:, -2:] < 0) | (predictions[:, -2:] > 1))),
                state=state.tolist(), predicted_actions=predictions.tolist(), recorded_actions=expected.tolist(),
            ))
        print(f"REPLAY episode={episode} completed={len(rows)}", flush=True)
    keys = ("arm_mae_first5_rad", "arm_mae_all50_rad", "hold_arm_mae_first5_rad",
            "hold_arm_mae_all50_rad", "gripper_mae_all50")
    return dict(
        model=wire.MODEL, checkpoint=str(checkpoint), fps=wire.FPS,
        samples=len(rows), episodes=episodes, action_order=wire.STATE_ORDER,
        fixed_noise_repeat_max_abs=repeat_error, loopback_http=transport,
        mean_metrics={key: float(np.mean([r[key] for r in rows])) for key in keys},
        median_warm_inference_ms=float(np.median([r["inference_ms"] for r in rows[1:]])),
        gripper_outside_unit_interval=sum(r["gripper_outside_unit_interval"] for r in rows),
        trials=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--split", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--serve", action="store_true")
    p.add_argument("--port", type=int, default=18770)
    p.add_argument("--noise-seed", type=int, help="Fixed sampling noise for transport comparisons")
    args = p.parse_args()
    if args.report is not None and (args.dataset is None or args.split is None):
        p.error("--report requires --dataset and --split")
    if not args.serve and args.report is None:
        p.error("Select --serve or --report")
    if not args.tokenizer.is_file() or not (args.checkpoint / "params").is_dir():
        p.error("Missing local tokenizer or checkpoint parameters")
    agent = load_policy(args.checkpoint, args.tokenizer)
    print("MODEL_LOADED", wire.MODEL, flush=True)
    if args.report is not None:
        result = evaluate(agent, args.dataset, args.split, args.checkpoint)
        with args.report.open("x") as output:
            json.dump(result, output, indent=2, allow_nan=False)
        print(json.dumps({k: v for k, v in result.items() if k != "trials"}), flush=True)
    if args.serve:
        with make_server(agent, args.port, noise_seed=args.noise_seed) as server:
            print("READY", wire.MODEL, args.port, flush=True)
            server.serve_forever()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def send_json(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send_json(200 if self.path == '/health' else 404,
                       {'ready': self.path == '/health', 'execution_enabled': False})

    def do_POST(self):
        if self.path != '/infer':
            self.send_json(404, {'error': 'Unknown route'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= MAX_BODY or self.headers.get('Transfer-Encoding'):
                raise ValueError('Invalid body length/encoding')
            upload_start = time.monotonic()
            deadline = upload_start + self.server.upload_timeout
            chunks = []
            remaining = length
            while remaining:
                budget = deadline - time.monotonic()
                if budget <= 0:
                    raise TimeoutError('Total body upload deadline exceeded')
                self.connection.settimeout(min(30, budget))
                chunk = self.rfile.read1(min(65536, remaining))
                if not chunk:
                    raise ValueError('Incomplete body')
                chunks.append(chunk)
                remaining -= len(chunk)
            body = b''.join(chunks)
            upload_ms = (time.monotonic() - upload_start) * 1000
            self.connection.settimeout(30)
            print(json.dumps(dict(event='BODY_RECEIVED', bytes=length, upload_ms=upload_ms)), flush=True)
            encoding = self.headers.get('Content-Encoding', 'identity')
            if encoding == 'gzip':
                with gzip.GzipFile(fileobj=io.BytesIO(body)) as source:
                    body = source.read(MAX_BODY + 1)
                if len(body) > MAX_BODY:
                    raise ValueError('Expanded body too large')
            elif encoding != 'identity':
                raise ValueError('Unsupported content encoding')
            request = json.loads(body)
            if not INFERENCE_LOCK.acquire(blocking=False):
                self.send_json(503, {'error': 'Inference busy; no request queued'})
                return
            try:
                result = self.server.process(request)
                result['transport'] = dict(request_bytes=length, body_receive_ms=upload_ms)
            finally:
                INFERENCE_LOCK.release()
        except TimeoutError:
            self.close_connection = True
            print(json.dumps(dict(event='UPLOAD_TIMEOUT', received_bytes=length-remaining,
                                  expected_bytes=length)), flush=True)
            self.send_json(408, {'error': 'Request body upload timed out'})
            return
        except (ValueError, TypeError, OverflowError) as exc:
            self.send_json(400, {'error': str(exc)})
            return
        except Exception as exc:
            print('INFERENCE_ERROR', repr(exc), flush=True)
            self.send_json(500, {'error': 'Inference failed; see server log'})
            return
        self.send_json(200, result)


if __name__ == "__main__":
    main()
