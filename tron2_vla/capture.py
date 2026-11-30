#!/usr/bin/env python3
"""Read color frames via librealsense C API using ctypes (not pyrealsense2).
Only Python standard library required. No firmware or robot operations.
"""
import argparse
import ctypes as C
import json
import math
from pathlib import Path
import struct
import time
import zlib

P = C.c_void_p
I = C.c_int

class SDK:
    def __init__(self, path):
        self.lib = C.CDLL(path)
        signatures = {
            'get_api_version': (I, []),
            'create_context': (P, [I]),
            'create_pipeline': (P, [P]),
            'create_config': (P, []),
            'config_enable_device': (None, [P, C.c_char_p]),
            'config_enable_stream': (None, [P, I, I, I, I, I, I]),
            'pipeline_start_with_config': (P, [P, P]),
            'pipeline_wait_for_frames': (P, [P, C.c_uint]),
            'embedded_frames_count': (I, [P]),
            'extract_frame': (P, [P, I]),
            'get_frame_stream_profile': (P, [P]),
            'get_stream_profile_data': (None, [P] + [C.POINTER(I)] * 5),
            'get_frame_width': (I, [P]),
            'get_frame_height': (I, [P]),
            'get_frame_stride_in_bytes': (I, [P]),
            'get_frame_data_size': (I, [P]),
            'get_frame_data': (P, [P]),
            'get_frame_number': (C.c_ulonglong, [P]),
            'get_frame_timestamp': (C.c_double, [P]),
            'get_frame_timestamp_domain': (I, [P]),
            'pipeline_stop': (None, [P]),
        }
        for name, (result, args) in signatures.items():
            fn = getattr(self.lib, 'rs2_' + name)
            fn.restype, fn.argtypes = result, args + [C.POINTER(P)]
        for name in ['release_frame', 'delete_pipeline_profile', 'delete_config',
                     'delete_pipeline', 'delete_context', 'free_error']:
            fn = getattr(self.lib, 'rs2_' + name)
            fn.restype, fn.argtypes = None, [P]
        self.lib.rs2_get_error_message.restype = C.c_char_p
        self.lib.rs2_get_error_message.argtypes = [P]

    def call(self, name, *args):
        error = P()
        result = getattr(self.lib, 'rs2_' + name)(*args, C.byref(error))
        if error:
            try:
                text = self.lib.rs2_get_error_message(error).decode(errors='replace')
            finally:
                self.lib.rs2_free_error(error)
            raise RuntimeError(name + ': ' + text)
        return result

    def free(self, name, handle):
        if handle:
            getattr(self.lib, 'rs2_' + name)(handle)


def png_bytes(width, height, rgb):
    if len(rgb) != width * height * 3:
        raise ValueError('Invalid RGB buffer length')
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    rows = b''.join(b'\0' + rgb[y*width*3:(y+1)*width*3] for y in range(height))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serial', help='RealSense SDK serial number')
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--library', default='/opt/homebrew/opt/librealsense/lib/librealsense2.dylib')
    parser.add_argument('--check-sdk', action='store_true', help='Load library only; do not access camera')
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 3600:
        parser.error('seconds must be in (0, 3600]')
    sdk = SDK(args.library)
    print('SDK API version:', sdk.call('get_api_version'), flush=True)
    if args.check_sdk:
        assert png_bytes(1, 1, b'\xff\0\0').startswith(b'\x89PNG')
        print('PASS: library load, API call, PNG encoder smoke test (no camera access)')
        return 0
    if args.serial is None:
        parser.error('--serial is required for camera capture')
    if args.output is None:
        parser.error('--output must specify a NEW directory outside any dataset')
    args.output.mkdir(parents=True, exist_ok=False)
    ctx = pipe = config = profile = None
    samples = []
    failure = None
    gaps = 0
    sample_image = None
    try:
        ctx = sdk.call('create_context', sdk.call('get_api_version'))
        pipe = sdk.call('create_pipeline', ctx)
        config = sdk.call('create_config')
        sdk.call('config_enable_device', config, args.serial.encode())
        # Official rs_sensor.h enums: COLOR=2, RGB8=5. Only this stream requested.
        sdk.call('config_enable_stream', config, 2, -1, 640, 480, 5, 30)
        profile = sdk.call('pipeline_start_with_config', pipe, config)
        print('Streaming RGB8 640x480 @30; warming up 30 frames...', flush=True)
        start = None
        warmup = 30
        while start is None or time.monotonic() - start < args.seconds:
            frames = sdk.call('pipeline_wait_for_frames', pipe, 5000)
            try:
                for index in range(sdk.call('embedded_frames_count', frames)):
                    frame = sdk.call('extract_frame', frames, index)
                    try:
                        sp = sdk.call('get_frame_stream_profile', frame)
                        values = [I() for _ in range(5)]
                        sdk.call('get_stream_profile_data', sp, *(C.byref(v) for v in values))
                        stream, fmt, _, _, fps = [v.value for v in values]
                        if stream != 2:
                            continue
                        if fmt != 5 or fps != 30:
                            raise RuntimeError('Unexpected stream format or nominal FPS')
                        w = sdk.call('get_frame_width', frame)
                        h = sdk.call('get_frame_height', frame)
                        stride = sdk.call('get_frame_stride_in_bytes', frame)
                        if (w, h) != (640, 480) or stride < w*3:
                            raise RuntimeError('Unexpected image dimensions/stride')
                        if warmup:
                            warmup -= 1
                            continue
                        now = time.monotonic()
                        if start is None:
                            start = now
                        n = sdk.call('get_frame_number', frame)
                        if samples:
                            gaps += max(0, n - samples[-1]['frame_number'] - 1)
                        samples.append(dict(frame_number=n, received_monotonic=now,
                                            device_timestamp_ms=sdk.call('get_frame_timestamp', frame),
                                            timestamp_domain=sdk.call('get_frame_timestamp_domain', frame)))
                        # Copy a real image while the SDK frame is still alive.
                        if sample_image is None:
                            if sdk.call('get_frame_data_size', frame) < stride*h:
                                raise RuntimeError('Short image buffer')
                            raw = C.string_at(sdk.call('get_frame_data', frame), stride*h)
                            sample_image = b''.join(raw[y*stride:y*stride+w*3] for y in range(h))
                        if len(samples) % 150 == 0:
                            print(f'Captured {len(samples)} frames', flush=True)
                    finally:
                        sdk.free('release_frame', frame)
            finally:
                sdk.free('release_frame', frames)
    except (Exception, KeyboardInterrupt) as exc:
        failure = f'{type(exc).__name__}: {exc}'
        print('Capture failed:', failure, flush=True)
    finally:
        if profile:
            try:
                sdk.call('pipeline_stop', pipe)
            except Exception as exc:
                failure = failure or str(exc)
            sdk.free('delete_pipeline_profile', profile)
        sdk.free('delete_config', config)
        sdk.free('delete_pipeline', pipe)
        sdk.free('delete_context', ctx)
    elapsed = samples[-1]['received_monotonic'] - samples[0]['received_monotonic'] if len(samples) > 1 else 0
    report = dict(serial=args.serial, frames=len(samples), measured_fps=(len(samples)-1)/elapsed if elapsed else None,
                  frame_number_gaps=gaps, error=failure, samples=samples,
                  note='Host arrival FPS is not physical synchronization. Timestamp domain must be checked before combining clocks.')
    (args.output/'report.json').write_text(json.dumps(report, indent=2))
    if sample_image is not None:
        (args.output/'sample.png').write_bytes(png_bytes(640, 480, sample_image))
    print(json.dumps({k:v for k,v in report.items() if k != 'samples'}, indent=2))
    print('Output:', args.output)
    return 1 if failure or not samples else 0

if __name__ == '__main__':
    raise SystemExit(main())
