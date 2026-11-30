#!/usr/bin/env python3
"""Camera-only diagnostic: one process/context, three pipelines and reader threads."""
import argparse
import ctypes as C
from datetime import datetime
import json
from pathlib import Path
import statistics
import threading
import time

from . import capture as probe

ROLES = ('cam_high', 'cam_right_wrist', 'cam_left_wrist')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=int, default=60)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--first', choices=ROLES, default=ROLES[0],
                        help='Camera to start first; preserve the order of the other two')
    parser.add_argument('--serials', nargs=3, metavar=('HIGH', 'RIGHT', 'LEFT'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 10 <= args.seconds <= 300:
        parser.error('--seconds must be between 10 and 300')
    sdk = probe.SDK('/opt/homebrew/opt/librealsense/lib/librealsense2.dylib')
    print('SDK API version:', sdk.call('get_api_version'), flush=True)
    if args.check_only:
        print('PASS: library and argument checks only; no camera access')
        return 0
    if args.serials is None or len(set(args.serials)) != len(ROLES):
        parser.error('--serials requires three distinct camera IDs')
    cameras = sorted(zip(ROLES, args.serials, strict=True),
                     key=lambda camera: camera[0] != args.first)
    print('Startup order:', ' -> '.join(role for role, _ in cameras), flush=True)
    out = args.output or Path('captures') / ('shared_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print('Output:', out, flush=True)
    stop = threading.Event()
    ctx = None
    jobs = []
    events = []
    lock = threading.Lock()

    def event(kind, serial, **details):
        row = dict(event=kind, serial=serial, monotonic=time.monotonic(), **details)
        with lock:
            events.append(row)
            print(json.dumps(row), flush=True)

    def read_frames(job):
        warmup = 30
        try:
            while not stop.is_set():
                frames = sdk.call('pipeline_wait_for_frames', job['pipe'], 5000)
                try:
                    for index in range(sdk.call('embedded_frames_count', frames)):
                        frame = sdk.call('extract_frame', frames, index)
                        try:
                            profile = sdk.call('get_frame_stream_profile', frame)
                            values = [C.c_int() for _ in range(5)]
                            sdk.call('get_stream_profile_data', profile, *(C.byref(v) for v in values))
                            stream, fmt, _, _, fps = [v.value for v in values]
                            if stream != 2:
                                continue
                            w = sdk.call('get_frame_width', frame)
                            h = sdk.call('get_frame_height', frame)
                            if (fmt, fps, w, h) != (5, 30, 640, 480):
                                raise RuntimeError('Unexpected RGB stream format')
                            if warmup:
                                warmup -= 1
                                continue
                            now = time.monotonic()
                            job['samples'].append(dict(
                                received_monotonic=now,
                                frame_number=sdk.call('get_frame_number', frame),
                                device_timestamp_ms=sdk.call('get_frame_timestamp', frame),
                                timestamp_domain=sdk.call('get_frame_timestamp_domain', frame)))
                            if len(job['samples']) == 1:
                                stride = sdk.call('get_frame_stride_in_bytes', frame)
                                if stride < w * 3 or sdk.call('get_frame_data_size', frame) < stride * h:
                                    raise RuntimeError('Invalid RGB buffer')
                                raw = C.string_at(sdk.call('get_frame_data', frame), stride * h)
                                rgb = b''.join(raw[y*stride:y*stride+w*3] for y in range(h))
                                (out / (job['role'] + '.png')).write_bytes(probe.png_bytes(w, h, rgb))
                                event('FIRST_FRAME', job['serial'])
                        finally:
                            sdk.free('release_frame', frame)
                finally:
                    sdk.free('release_frame', frames)
        except Exception as exc:
            job['errors'].append(str(exc))
            event('READ_ERROR', job['serial'], error=str(exc))

    try:
        ctx = sdk.call('create_context', sdk.call('get_api_version'))
        for role, serial in cameras:
            job = dict(role=role, serial=serial, pipe=None, config=None,
                       profile=None, thread=None, samples=[], errors=[])
            jobs.append(job)
            event('START_BEGIN', serial)
            try:
                job['pipe'] = sdk.call('create_pipeline', ctx)
                job['config'] = sdk.call('create_config')
                sdk.call('config_enable_device', job['config'], serial.encode())
                sdk.call('config_enable_stream', job['config'], 2, -1, 640, 480, 5, 30)
                job['profile'] = sdk.call('pipeline_start_with_config', job['pipe'], job['config'])
                event('START_OK', serial)
                job['thread'] = threading.Thread(target=read_frames, args=(job,))
                job['thread'].start()
            except Exception as exc:
                job['errors'].append(str(exc))
                event('START_ERROR', serial, error=str(exc))
            if serial != cameras[-1][1]:
                stop.wait(5)
        print(f'All launch attempts finished; observing for {args.seconds} seconds', flush=True)
        stop.wait(args.seconds + 2)
    finally:
        stop.set()
        # Readers have bounded SDK waits; never delete a pipeline under an active reader.
        for job in jobs:
            if job['thread'] is not None:
                job['thread'].join()
        for job in reversed(jobs):
            if job['profile']:
                try:
                    sdk.call('pipeline_stop', job['pipe'])
                except Exception as exc:
                    job['errors'].append('stop: ' + str(exc))
            sdk.free('delete_pipeline_profile', job['profile'])
            sdk.free('delete_config', job['config'])
            sdk.free('delete_pipeline', job['pipe'])
        sdk.free('delete_context', ctx)
        summaries, ranges = [], []
        for job in jobs:
            samples = job['samples']
            (out / (job['role'] + '_samples.json')).write_text(json.dumps(samples))
            elapsed = samples[-1]['received_monotonic'] - samples[0]['received_monotonic'] if len(samples) > 1 else 0
            intervals = [(b['received_monotonic'] - a['received_monotonic']) * 1000
                         for a, b in zip(samples, samples[1:])]
            if elapsed:
                ranges.append((samples[0]['received_monotonic'], samples[-1]['received_monotonic']))
            summaries.append(dict(role=job['role'], serial=job['serial'], frames=len(samples),
                                  measured_fps=(len(samples)-1)/elapsed if elapsed else None,
                                  arrival_interval_max_ms=max(intervals) if intervals else None,
                                  arrival_interval_median_ms=statistics.median(intervals) if intervals else None,
                                  frame_number_gaps=sum(max(0, b['frame_number']-a['frame_number']-1) for a,b in zip(samples,samples[1:])),
                                  frame_number_nonincreasing=sum(b['frame_number']<=a['frame_number'] for a,b in zip(samples,samples[1:])),
                                  errors=job['errors']))
        overlap = max(0, min(r[1] for r in ranges)-max(r[0] for r in ranges)) if len(ranges)==3 else 0
        passed = len(summaries)==3 and overlap >= args.seconds-2 and all(not s['errors'] and s['frames']>0 for s in summaries)
        report = dict(passed=passed, cameras=summaries, concurrent_capture_overlap_seconds=overlap,
                      note='Host receive-time overlap is not physical synchronization; camera-only diagnostic.')
        (out / 'events.json').write_text(json.dumps(events, indent=2))
        (out / 'summary.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        print('Output:', out, flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
