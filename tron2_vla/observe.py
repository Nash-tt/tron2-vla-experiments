#!/usr/bin/env python3
"""Read-only three-camera + TRON2 WebSocket observation collector.
Run with python -I. No motion, mode, or firmware commands.
"""
import ctypes as C
import json
import math
import threading
import time
import uuid

from . import capture as probe

READ_ONLY = {'request_get_joint_state': 'response_get_joint_state',
             'request_get_limx_2fclaw_state': 'response_get_limx_2fclaw_state'}


def finite_vector(value, name):
    if not isinstance(value, list) or not value or not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value
    ):
        raise ValueError('Invalid numeric array: ' + name)


def validate_state(data, kind):
    if not isinstance(data, dict) or data.get('result') != 'success':
        raise ValueError('Robot query failed: ' + str(data))
    if kind == 'request_get_joint_state':
        finite_vector(data.get('q'), 'q')
        names = data.get('names')
        if not isinstance(names, list) or (names and (
            len(names) != len(data['q']) or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names)
        )):
            raise ValueError('Invalid joint names')
        for field in ('dq', 'tau'):
            if field in data:
                finite_vector(data[field], field)
                if len(data[field]) != len(data['q']):
                    raise ValueError('Joint array length mismatch')
    else:
        for side in ('left', 'right'):
            for field in ('opening', 'speed', 'force'):
                value = data.get(side + '_' + field)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 100:
                    raise ValueError('Invalid gripper field: ' + side + '_' + field)


def receive(ws, predicate, timeout):
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Robot response timeout')
        ws.settimeout(remaining)
        raw = ws.recv()
        if not raw:
            raise ConnectionError('Robot disconnected')
        message = json.loads(raw)
        if isinstance(message, dict) and predicate(message):
            return message


def query(ws, accid, kind, timeout):
    # Explicit allowlist: there is no arbitrary command passthrough.
    response_title = READ_ONLY[kind]
    guid = uuid.uuid4().hex
    sent = time.monotonic()
    ws.send(json.dumps(dict(accid=accid, title=kind, guid=guid,
                            timestamp=int(time.time() * 1000), data={})))
    response = receive(ws, lambda m: m.get('title') == response_title
                       and m.get('guid') == guid and m.get('accid') == accid, timeout)
    received = time.monotonic()
    validate_state(response.get('data'), kind)
    return dict(data=response['data'], response_timestamp=response.get('timestamp'),
                request_monotonic=sent, received_monotonic=received,
                round_trip_ms=(received - sent) * 1000)


class Collector:
    """Latest-value buffers. Each camera image is immutable packed RGB bytes."""
    def __init__(self, serials, host, port, robot_hz, timeout):
        self.serials, self.host, self.port = serials, host, port
        self.robot_hz, self.timeout = robot_hz, timeout
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.cameras, self.robot, self.errors, self.threads = {}, None, [], []
        self.sdk = self.ctx = None
        self.jobs = []
        self.started = False

    def failed(self, source, exc):
        with self.lock:
            self.errors.append(dict(source=source, error=f'{type(exc).__name__}: {exc}'))
        self.stop.set()

    def start(self):
        if self.started or self.stop.is_set():
            raise RuntimeError('Collector is single-use')
        self.started = True
        try:
            self.sdk = probe.SDK('/opt/homebrew/opt/librealsense/lib/librealsense2.dylib')
            self.ctx = self.sdk.call('create_context', self.sdk.call('get_api_version'))
            for index, serial in enumerate(self.serials):
                if self.stop.is_set():
                    raise RuntimeError('Collector failed during startup')
                job = dict(serial=serial, pipe=None, config=None, profile=None)
                self.jobs.append(job)
                job['pipe'] = self.sdk.call('create_pipeline', self.ctx)
                job['config'] = self.sdk.call('create_config')
                self.sdk.call('config_enable_device', job['config'], serial.encode())
                self.sdk.call('config_enable_stream', job['config'], 2, -1, 640, 480, 5, 30)
                job['profile'] = self.sdk.call('pipeline_start_with_config', job['pipe'], job['config'])
                thread = threading.Thread(target=self.camera_loop, args=(serial, job['pipe']))
                thread.start()
                self.threads.append(thread)
                if index < len(self.serials) - 1 and self.stop.wait(5):
                    raise RuntimeError('Collector failed during startup')
            if self.stop.is_set():
                raise RuntimeError('Collector failed during startup')
            thread = threading.Thread(target=self.robot_loop)
            thread.start()
            self.threads.append(thread)
        except BaseException as exc:
            self.failed('startup', exc)
            self.close()
            raise

    def close(self):
        self.stop.set()
        # Bounded SDK/WS reads must finish before any handle is destroyed.
        for thread in self.threads:
            thread.join()
        self.threads.clear()
        for job in reversed(self.jobs):
            if job['profile']:
                try:
                    self.sdk.call('pipeline_stop', job['pipe'])
                except Exception as exc:
                    self.failed('camera_stop:' + job['serial'], exc)
            for name, key in [('delete_pipeline_profile', 'profile'),
                              ('delete_config', 'config'), ('delete_pipeline', 'pipe')]:
                try:
                    self.sdk.free(name, job[key])
                except Exception as exc:
                    self.failed('camera_cleanup:' + job['serial'], exc)
        self.jobs.clear()
        if self.sdk and self.ctx:
            try:
                self.sdk.free('delete_context', self.ctx)
            except Exception as exc:
                self.failed('context_cleanup', exc)
            self.ctx = None

    def snapshot(self):
        with self.lock:
            return dict(self.cameras), self.robot, list(self.errors)

    def camera_loop(self, serial, pipe):
        sdk = self.sdk
        try:
            warmup, previous, gaps, count = 30, None, 0, 0
            while not self.stop.is_set():
                frames = sdk.call('pipeline_wait_for_frames', pipe, 5000)
                try:
                    for index in range(sdk.call('embedded_frames_count', frames)):
                        frame = sdk.call('extract_frame', frames, index)
                        try:
                            sp = sdk.call('get_frame_stream_profile', frame)
                            values = [C.c_int() for _ in range(5)]
                            sdk.call('get_stream_profile_data', sp, *(C.byref(v) for v in values))
                            stream, fmt, _, _, fps = [v.value for v in values]
                            if stream != 2:
                                continue
                            if (fmt, fps) != (5, 30):
                                raise ValueError('Unexpected color format')
                            if warmup:
                                warmup -= 1
                                continue
                            received = time.monotonic()
                            w, h = sdk.call('get_frame_width', frame), sdk.call('get_frame_height', frame)
                            stride = sdk.call('get_frame_stride_in_bytes', frame)
                            if (w, h) != (640, 480) or stride < w * 3 or sdk.call('get_frame_data_size', frame) < stride * h:
                                raise ValueError('Invalid RGB dimensions/buffer')
                            n = sdk.call('get_frame_number', frame)
                            if previous is not None:
                                if n <= previous:
                                    raise ValueError('Frame number repeated or reversed')
                                gaps += max(0, n - previous - 1)
                            previous, count = n, count + 1
                            raw = C.string_at(sdk.call('get_frame_data', frame), stride * h)
                            rgb = raw if stride == w * 3 else b''.join(raw[y*stride:y*stride+w*3] for y in range(h))
                            sample = dict(serial=serial, width=w, height=h, format='RGB8', rgb=rgb,
                                          frame_number=n, received_monotonic=received,
                                          sdk_timestamp_ms=sdk.call('get_frame_timestamp', frame),
                                          timestamp_domain=sdk.call('get_frame_timestamp_domain', frame),
                                          frames_copied=count, frame_number_gaps=gaps)
                            with self.lock:
                                self.cameras[serial] = sample
                        finally:
                            sdk.free('release_frame', frame)
                finally:
                    sdk.free('release_frame', frames)
        except Exception as exc:
            self.failed('camera:' + serial, exc)

    def robot_loop(self):
        ws = None
        try:
            import websocket
            ws = websocket.create_connection(f'ws://{self.host}:{self.port}', timeout=self.timeout)
            info = receive(ws, lambda m: m.get('title') == 'notify_robot_info', self.timeout)
            accid = info.get('accid') or info.get('data', {}).get('accid')
            if not isinstance(accid, str) or not accid:
                raise ValueError('Missing robot accid')
            while not self.stop.is_set():
                tick = time.monotonic()
                joints = query(ws, accid, 'request_get_joint_state', self.timeout)
                grippers = query(ws, accid, 'request_get_limx_2fclaw_state', self.timeout)
                with self.lock:
                    self.robot = dict(joints=joints, grippers=grippers, ordered_state=None,
                                      mapping_verified=False)
                self.stop.wait(max(0, 1 / self.robot_hz - (time.monotonic() - tick)))
        except Exception as exc:
            self.failed('robot', exc)
        finally:
            if ws:
                ws.close()


def observation(cameras, robot, serials, now, max_age, max_skew):
    missing = [s for s in serials if s not in cameras]
    if robot is None:
        missing.append('robot')
    times = [c['received_monotonic'] for c in cameras.values()]
    if robot:
        times.extend(robot[k]['received_monotonic'] for k in ('joints', 'grippers'))
    oldest_age = max((now - t for t in times), default=None)
    skew = max(times) - min(times) if times else None
    timing_ok = not missing and bool(times) and all(math.isfinite(t) and 0 <= now - t <= max_age for t in times) and skew <= max_skew
    return dict(received_monotonic=now, missing=missing, timing_ok=timing_ok,
                oldest_receive_age_ms=None if oldest_age is None else oldest_age * 1000,
                receive_time_spread_ms=None if skew is None else skew * 1000,
                cameras={s: {k: v for k, v in c.items() if k != 'rgb'} for s, c in cameras.items()},
                robot=robot, model_ready=False,
                note='Receive-time checks do not prove sensor freshness or physical synchronization. Camera roles and state mapping unverified.')
