#!/usr/bin/env python3
"""TRON2 pi0.5 inference and full action-chunk execution."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import time
import uuid

from . import observe, protocol as pi05, transport

FILTER_RATIO = 0.1
ROBOT_TIMEOUT = 2
CAMERA_START_ORDER = ('left_wrist_0_rgb', 'base_0_rgb', 'right_wrist_0_rgb')
# Dual-arm bounds from the TRON2 user manual and SDK MoveJ table, in protocol order.
ARM_LIMITS = (
    (-3.1416, 2.6005), (-0.2618, 2.9671), (-3.6652, 1.4835),
    (-2.6180, 0.2618), (-1.7453, 1.3963), (-0.7505, 0.7505), (-0.7505, 0.7505),
    (-3.1416, 2.6005), (-2.9671, 0.2618), (-1.4835, 3.6652),
    (-2.6180, 0.2618), (-1.3963, 1.7453), (-0.7505, 0.7505), (-0.7505, 0.7505),
)
HEAD_LIMITS = ((-math.pi / 4, math.pi / 3), (-math.pi / 2, math.pi / 2))


def snapshot_request(collector, cameras_by_key, image_format, after):
    deadline = time.monotonic() + 30
    while True:
        cameras, robot, errors = collector.snapshot()
        if errors or collector.stop.is_set():
            raise RuntimeError(f'Observation collector stopped: {errors}')
        now = time.monotonic()
        timing = observe.observation(cameras, robot, collector.serials, now, .5, .25)
        if timing['timing_ok'] and now - timing['oldest_receive_age_ms'] / 1000 > after:
            break
        if now >= deadline:
            raise TimeoutError(f'No complete fresh observation: {timing["missing"]}')
        collector.stop.wait(.05)

    joints, grippers = robot["joints"]["data"], robot["grippers"]["data"]
    observe.validate_state(joints, "request_get_joint_state")
    observe.validate_state(grippers, "request_get_limx_2fclaw_state")
    names = pi05.ARM_JOINTS + pi05.HEAD_JOINTS
    joint_values = dict(zip(joints["names"] or names, joints["q"], strict=True))
    if set(joint_values) != set(names):
        raise ValueError("Unexpected controller joint names")
    arm = [joint_values[name] for name in pi05.ARM_JOINTS]
    head = [joint_values[name] for name in pi05.HEAD_JOINTS]
    openings = [grippers[f"{side}_opening"] / 100 for side in ("left", "right")]
    images = {}
    for key, serial in cameras_by_key.items():
        frame = cameras[serial]
        if (frame["serial"], frame["format"], frame["width"], frame["height"]) != (serial, "RGB8", 640, 480):
            raise ValueError(f"Unexpected RGB frame for {key}")
        images[key] = frame["rgb"]
    timing["head_reference_rad"] = head
    return transport.build_request(arm + openings, images, image_format), timing


def synthetic_request(image_format):
    pixel_data = bytes([128]) * (640 * 480 * 3)
    return transport.build_request([0.0] * pi05.DIMENSIONS,
                                   dict.fromkeys(pi05.IMAGE_KEYS, pixel_data), image_format), {"synthetic": True}


def send_robot(ws, robot_id, title, data):
    guid = uuid.uuid4().hex
    ws.send(json.dumps(dict(
        accid=robot_id, title=title, timestamp=int(time.time() * 1000),
        guid=guid, data=data,
    ), allow_nan=False))
    return guid


def check_joint_limits(actions, head):
    arm_count = len(pi05.ARM_JOINTS)
    names = pi05.ARM_JOINTS + pi05.HEAD_JOINTS
    for step, action in enumerate(actions, 1):
        targets = action[:arm_count] + head
        for name, target, (lower, upper) in zip(names, targets, ARM_LIMITS + HEAD_LIMITS, strict=True):
            if not lower <= target <= upper:
                raise ValueError(f'Step {step}: {name} target {target:.4f} rad outside [{lower}, {upper}]')


def wait_for_step(ws, gripper_guid, step_deadline):
    import websocket

    ack_deadline = time.monotonic() + ROBOT_TIMEOUT
    acknowledged = False
    while True:
        remaining = (step_deadline if acknowledged else ack_deadline) - time.monotonic()
        if remaining <= 0:
            break
        ws.settimeout(remaining)
        try:
            raw = ws.recv()
        except websocket.WebSocketTimeoutException:
            break
        if not raw:
            raise ConnectionError('Robot disconnected during motion')
        message = json.loads(raw)
        title = message.get('title')
        if title == 'notify_invalid_request':
            raise RuntimeError(f'Robot rejected a motion command: {message.get("data")}')
        if title in ('notify_servoJ', 'notify_servoj'):
            raise RuntimeError(f'ServoJ failure: {message.get("data")}')
        if title == 'response_set_limx_2fclaw_cmd' and message.get('guid') == gripper_guid:
            data = message.get('data', {})
            if data.get('result') != 'success':
                raise RuntimeError(f'Gripper command failure: {data}')
            acknowledged = True
    if not acknowledged:
        raise TimeoutError('Robot did not acknowledge the gripper command')


def execute_chunk(actions, head, stop, host, port, robot_id):
    import websocket

    check_joint_limits(actions, head)
    period = 1 / pi05.FPS
    ws = websocket.create_connection(f'ws://{host}:{port}', timeout=ROBOT_TIMEOUT)
    try:
        info = observe.receive(ws, lambda value: value.get('title') == 'notify_robot_info', ROBOT_TIMEOUT)
        reported_id = info.get('accid') or info.get('data', {}).get('accid')
        if reported_id != robot_id:
            raise RuntimeError(f'Expected robot {robot_id}, received {reported_id!r}')
        for step, action in enumerate(actions, 1):
            if stop.is_set():
                raise RuntimeError('Observation collector stopped during execution')
            step_deadline = time.monotonic() + period
            ws.settimeout(ROBOT_TIMEOUT)
            send_robot(ws, robot_id, 'request_servoj', dict(
                filter_ratio=FILTER_RATIO, q=action[:len(pi05.ARM_JOINTS)] + head,
            ))
            gripper_guid = send_robot(ws, robot_id, 'request_set_limx_2fclaw_cmd', dict(
                left_opening=max(0.0, min(100.0, action[-2] * 100.0)),
                right_opening=max(0.0, min(100.0, action[-1] * 100.0)),
                left_speed=50, left_force=50, right_speed=50, right_force=50,
            ))
            wait_for_step(ws, gripper_guid, step_deadline)
            if step % 10 == 0:
                print(f'Sent {step}/{pi05.HORIZON} steps', flush=True)
    finally:
        ws.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--infer-only', action='store_true',
                       help='Read one observation from the robot and save one prediction')
    modes.add_argument('--dry-run', action='store_true',
                       help='Send one synthetic observation to the inference server')
    modes.add_argument('--execute', action='store_true',
                       help='Send each validated pi0.5 action chunk to the robot after START')
    parser.add_argument('--robot-host')
    parser.add_argument('--robot-port', type=int, default=5000)
    parser.add_argument('--robot-id', help='Controller account ID, required for execution')
    parser.add_argument('--left-camera', help='Left wrist RealSense SDK serial')
    parser.add_argument('--right-camera', help='Right wrist RealSense SDK serial')
    parser.add_argument('--high-camera', help='High camera RealSense SDK serial')
    parser.add_argument('--image-format', choices=transport.IMAGE_FORMATS, default='rgb8')
    parser.add_argument('--url', default=transport.DEFAULT_URL)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cameras = dict(zip(CAMERA_START_ORDER, (args.left_camera, args.high_camera, args.right_camera), strict=True))
    if not args.dry_run and (not args.robot_host or not all(cameras.values()) or len(set(cameras.values())) != 3):
        parser.error('Live observations require --robot-host and three distinct camera serials')
    if args.execute and not args.robot_id:
        parser.error('--execute requires --robot-id')
    opener = transport.make_opener(args.url)

    if args.execute:
        print(f'Real robot mode: {pi05.HORIZON} steps per observation at {pi05.FPS} Hz')
        print('Keep the emergency stop accessible and clear the robot workspace.')
        if input("Type 'START' to begin (Ctrl+C to abort): ").strip().upper() != 'START':
            return 0

    output = args.output or Path(f"runs/live_execute_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}")
    output.mkdir(parents=True, exist_ok=False)
    collector = None
    completed = 0
    last_chunk_end = 0.0
    print(f'Logging to {output}', flush=True)
    try:
        if not args.dry_run:
            print('Camera startup order:', ' -> '.join(CAMERA_START_ORDER), flush=True)
            collector = observe.Collector(list(cameras.values()), args.robot_host, args.robot_port, 5, 5)
            collector.start()

        while True:
            if args.dry_run:
                payload, metadata = synthetic_request(args.image_format)
            else:
                payload, metadata = snapshot_request(collector, cameras, args.image_format, after=last_chunk_end)
            print(f'Requesting {pi05.MODEL} at {args.url}', flush=True)
            start = time.monotonic()
            body = transport.encode_body(payload)
            result = transport.send_request(args.url, opener, payload, body)
            elapsed_ms = (time.monotonic() - start) * 1000
            completed += 1
            transport.write_json(output / f'iteration_{completed:04d}.json', dict(
                iteration=completed, timestamp=datetime.now().isoformat(),
                observation=metadata, state=payload['state'],
                joint_state=payload['state'][:len(pi05.ARM_JOINTS)],
                inference_ms=elapsed_ms, image_format=args.image_format,
                result={key: value for key, value in result.items() if key != 'actions'},
                actions=result['actions'],
            ))
            print(
                f'Prediction {completed}: {result["action_shape"]}, {result["fps"]} Hz, '
                f'{elapsed_ms:.0f} ms round trip, executable={result["executable"]}',
                flush=True,
            )
            if not args.execute:
                return 0
            # The server provides predictions; --execute and START select local actuation.
            execute_chunk(result['actions'], metadata['head_reference_rad'], collector.stop,
                          args.robot_host, args.robot_port, args.robot_id)
            last_chunk_end = time.monotonic()
    except KeyboardInterrupt:
        print('Stopped by user', file=sys.stderr)
        return 130
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    finally:
        if collector is not None:
            collector.close()


if __name__ == '__main__':
    raise SystemExit(main())
