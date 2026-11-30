#!/usr/bin/env python3
"""Read-only LeRobot v3 audit. Run with python -I; outputs must be outside dataset.
Dependencies: numpy, pyarrow>=21; optional imageio-ffmpeg for --videos full.
Warnings are review candidates, not automatic deletion recommendations.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New report directory outside dataset')
    parser.add_argument('--videos', choices=['skip', 'full'], default='full')
    parser.add_argument('--joint-jump', type=float, default=0.25, help='Heuristic rad/frame threshold for first 14 TRON2 joints')
    parser.add_argument('--timeout', type=int, default=180, help='Decode timeout per video in seconds')
    args = parser.parse_args()
    root, out = args.dataset.resolve(), args.output.resolve()
    if out == root or root in out.parents:
        parser.error('Report directory must be outside the dataset')
    if out.exists():
        parser.error('Output directory already exists; choose a new directory (no overwrite)')
    if not root.is_dir() or args.joint_jump <= 0 or args.timeout <= 0:
        parser.error('Dataset must exist; thresholds/timeouts must be positive')
    out.mkdir(parents=True)
    findings, episodes_report, videos_report = [], [], []
    def issue(level, code, message, episode=None, **details):
        findings.append(dict(level=level, code=code, episode=episode, message=message, **details))
    def read_parquet(path):
        try:
            return pq.read_table(path)
        except Exception as exc:
            issue('ERROR', 'PARQUET_READ', str(exc), file=str(path))
            return None
    def safe_path(template, **values):
        p = (root / template.format(**values)).resolve()
        if root not in p.parents:
            raise ValueError('Metadata path escapes dataset')
        return p
    def positions(mask):
        return np.flatnonzero(mask).tolist()
    try:
        info = json.loads((root / 'meta/info.json').read_text())
        fps = float(info['fps'])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid fps')
    except Exception as exc:
        (out / 'fatal.txt').write_text(str(exc))
        print('Cannot read dataset info:', exc)
        return 2
    features = info['features']
    cameras = [k for k,v in features.items() if v['dtype'] == 'video']
    if info.get('codebase_version') != 'v3.0':
        issue('WARNING', 'VERSION', 'This script targets LeRobot v3.0')
    tasks_table = read_parquet(root / 'meta/tasks.parquet')
    tasks = {}
    if tasks_table is not None:
        for row in tasks_table.to_pylist():
            idx = row.get('task_index')
            text = next((row[k] for k in ['task', '__index_level_0__', 'task_description'] if isinstance(row.get(k), str)), None)
            if idx in tasks:
                issue('ERROR', 'DUPLICATE_TASK', 'Duplicate task index', task_index=idx)
            tasks[idx] = text
            if not text or not text.strip():
                issue('ERROR', 'EMPTY_TASK', 'Task text missing/empty', task_index=idx)
        if len(tasks) != info.get('total_tasks'):
            issue('ERROR', 'TASK_COUNT', 'Task count differs from info.json')
    meta_rows = []
    for f in sorted((root / 'meta/episodes').rglob('*.parquet')):
        t = read_parquet(f)
        if t is not None:
            meta_rows.extend(t.to_pylist())
    meta = {}
    for row in meta_rows:
        eid = row['episode_index']
        if eid in meta:
            issue('ERROR', 'DUPLICATE_EPISODE_META', 'Duplicate episode metadata', eid)
        meta[eid] = row
    if len(meta) != info.get('total_episodes'):
        issue('ERROR', 'EPISODE_COUNT', 'Episode metadata count differs from info.json', actual=len(meta))
    parts, origins, seen_dtype = {}, {}, set()
    for f in sorted((root / 'data').rglob('*.parquet')):
        t = read_parquet(f)
        if t is None:
            continue
        for k, spec in features.items():
            if spec['dtype'] == 'video':
                continue
            if k not in t.column_names:
                issue('ERROR', 'MISSING_COLUMN', k, file=str(f))
            elif spec['dtype'] == 'float32':
                dtype = t.schema.field(k).type
                scalar = dtype.value_type if pa.types.is_list(dtype) or pa.types.is_fixed_size_list(dtype) else dtype
                if scalar != pa.float32() and k not in seen_dtype:
                    issue('WARNING', 'DTYPE_MISMATCH', 'Metadata declares float32 but parquet stores '+str(dtype), column=k)
                    seen_dtype.add(k)
        if 'episode_index' not in t.column_names:
            continue
        for row in t.to_pylist():
            eid = row['episode_index']
            parts.setdefault(eid, []).append(row)
            origins.setdefault(eid, set()).add(f.resolve())
    total = sum(map(len, parts.values()))
    if total != info.get('total_frames'):
        issue('ERROR', 'FRAME_COUNT', 'Frame count differs from info.json', actual=total, declared=info.get('total_frames'))
    if set(parts) != set(meta):
        issue('ERROR', 'EPISODE_SET', 'Frame and metadata episode IDs differ', data_only=sorted(set(parts)-set(meta)), meta_only=sorted(set(meta)-set(parts)))
    all_indices, matrices, hashes, video_refs = [], {}, {}, {}
    for eid, rows in sorted(parts.items()):
        report = {'episode': eid, 'frames': len(rows), 'duration_seconds': len(rows)/fps}
        episodes_report.append(report)
        m = meta.get(eid)
        try:
            fi = np.array([r['frame_index'] for r in rows])
            ix = np.array([r['index'] for r in rows])
            ts = np.array([r['timestamp'] for r in rows], dtype=float)
            all_indices.extend(ix.tolist())
            if not np.array_equal(fi, np.arange(len(rows))):
                issue('ERROR', 'FRAME_INDEX', 'Frame indices are not contiguous in storage order', eid)
            if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0):
                issue('ERROR', 'TIMESTAMP_ORDER', 'Nonfinite or nonincreasing timestamp', eid)
            if not np.allclose(ts, np.arange(len(rows))/fps, atol=0.002, rtol=0):
                issue('WARNING', 'TIMESTAMP_GRID', 'Timestamp differs from frame_index/fps by >2ms', eid)
            used_tasks = set(r['task_index'] for r in rows)
            if not used_tasks <= set(tasks):
                issue('ERROR', 'UNKNOWN_TASK', 'Frames reference unknown task IDs', eid)
            if m:
                if len(rows) != m['length'] or not np.array_equal(ix, np.arange(m['dataset_from_index'], m['dataset_to_index'])):
                    issue('ERROR', 'EPISODE_RANGE', 'Length/global index range disagrees with metadata', eid)
                expected = safe_path(info['data_path'], chunk_index=m['data/chunk_index'], file_index=m['data/file_index'])
                if origins[eid] != {expected}:
                    issue('ERROR', 'DATA_REFERENCE', 'Episode metadata points to different parquet file', eid)
                if set(m.get('tasks', [])) != {tasks.get(t) for t in used_tasks}:
                    issue('WARNING', 'TASK_TEXT_MISMATCH', 'Episode task texts disagree with task table', eid)
            arrays = {}
            for k, spec in features.items():
                if spec['dtype'] != 'float32' or len(spec['shape']) != 1 or spec['shape'][0] <= 1:
                    continue
                try:
                    a = np.asarray([r[k] for r in rows], dtype=float)
                    if a.shape != (len(rows), spec['shape'][0]):
                        raise ValueError(f'Unexpected shape {a.shape}')
                except Exception as exc:
                    issue('ERROR', 'VECTOR_SHAPE', str(exc), eid, column=k)
                    continue
                arrays[k] = a
                if not np.all(np.isfinite(a)):
                    issue('ERROR', 'NONFINITE', 'NaN/Inf/null in vector', eid, column=k, frames=positions(~np.isfinite(a).all(axis=1)))
                    continue
                matrices.setdefault(k, []).append(a)
                zero = np.all(a == 0, axis=1)
                report[k+'_zero_frames'] = int(zero.sum())
                if zero.any():
                    issue('WARNING', 'ALL_ZERO_VECTOR', 'All-zero vector: inspect startup placeholders or missing messages', eid, column=k, frames=positions(zero))
                if 'ee_pose' in k:
                    qnorm = np.linalg.norm(a[:, 3:7], axis=1)
                    invalid = np.abs(qnorm - 1) > 0.02
                    if invalid.any():
                        issue('WARNING', 'QUATERNION_NORM', 'Quaternion norm differs from 1 by >0.02 (including zero placeholders)', eid, column=k, frames=positions(invalid))
                if k in ('action', 'observation.state'):
                    if len(a) > 1:
                        delta = np.abs(np.diff(a[:, :14], axis=0))
                        report[k+'_max_joint_step'] = float(delta.max())
                        jumps = (delta > args.joint_jump).any(axis=1)
                        if info.get('robot_type') == 'tron2' and jumps.any():
                            issue('WARNING', 'JOINT_JUMP', 'Joint change exceeds heuristic threshold; not a verified hardware limit', eid, column=k, destination_frames=(np.flatnonzero(jumps)+1).tolist(), threshold=args.joint_jump)
                        stationary = np.all(np.abs(np.diff(a, axis=0)) < 1e-6, axis=1)
                        report[k+'_identical_transition_ratio'] = float(stationary.mean())
                        if stationary.mean() > 0.5:
                            issue('WARNING', 'MOSTLY_STATIC', 'More than 50% of consecutive vectors identical within 1e-6', eid, column=k)
            if 'action' in arrays and 'observation.state' in arrays:
                a, s = arrays['action'], arrays['observation.state']
                if a.shape == s.shape and np.isfinite(a).all() and np.isfinite(s).all():
                    report['action_state_mae'] = float(np.abs(a-s).mean())
                    if np.array_equal(a, s):
                        issue('WARNING', 'ACTION_EQUALS_STATE', 'Entire trajectory action equals state; verify command/state topic mapping', eid)
                    digest = hashlib.sha256(a.tobytes()+s.tobytes()).hexdigest()
                    if digest in hashes:
                        issue('WARNING', 'DUPLICATE_TRAJECTORY', 'Exact same action/state sequence as another episode', eid, other_episode=hashes[digest])
                    hashes[digest] = eid
            if m:
                for camera in cameras:
                    prefix = 'videos/'+camera+'/'
                    vp = safe_path(info['video_path'], video_key=camera, chunk_index=m[prefix+'chunk_index'], file_index=m[prefix+'file_index'])
                    start, end = float(m[prefix+'from_timestamp']), float(m[prefix+'to_timestamp'])
                    if not np.isfinite([start,end]).all() or start < 0 or end <= start:
                        issue('ERROR', 'VIDEO_TIME_RANGE', 'Invalid video timestamp range', eid, camera=camera)
                    elif abs((end-start)*fps-len(rows)) > 1.1:
                        issue('ERROR', 'VIDEO_RANGE_LENGTH', 'Video interval differs from episode length by >1 frame', eid, camera=camera)
                    video_refs.setdefault(vp, []).append((eid,camera,start,end))
        except Exception as exc:
            issue('ERROR', 'EPISODE_CHECK_FAILED', str(exc), eid)
    if sorted(all_indices) != list(range(total)):
        issue('ERROR', 'GLOBAL_INDEX', 'Global indices have duplicates, gaps or do not start at zero')
    numeric_summary = {}
    try:
        saved_stats = json.loads((root/'meta/stats.json').read_text())
    except Exception as exc:
        issue('WARNING', 'STATS_READ', str(exc))
        saved_stats = {}
    for k, pieces in matrices.items():
        a = np.concatenate(pieces)
        stats = {name: val.tolist() for name,val in [('min',a.min(0)),('max',a.max(0)),('mean',a.mean(0)),('std',a.std(0))]}
        stats['count'] = len(a)
        stats['names'] = features[k].get('names')
        numeric_summary[k] = stats
        for stat in ['min','max','mean','std']:
            try:
                ref = np.asarray(saved_stats[k][stat], dtype=float)
                actual = np.asarray(stats[stat])
                if ref.shape != actual.shape or not np.isfinite(ref).all() or not np.allclose(ref,actual,atol=1e-4,rtol=0.01):
                    issue('WARNING', 'STATS_MISMATCH', 'Stored statistic differs from full-data recomputation', column=k, statistic=stat)
            except (KeyError, ValueError, TypeError):
                issue('WARNING', 'STATS_MISSING', 'Missing or malformed statistic', column=k, statistic=stat)
    actual_videos = {p.resolve() for p in (root/'videos').rglob('*.mp4')}
    if len(actual_videos) != info.get('total_videos'):
        issue('WARNING', 'VIDEO_FILE_COUNT', 'Video file count differs from total_videos; shared v3 files may be legitimate', actual=len(actual_videos))
    for p in sorted(actual_videos-set(video_refs)):
        issue('WARNING', 'UNREFERENCED_VIDEO', 'Video not referenced by inspected episode metadata', file=str(p))
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg and args.videos == 'full':
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    if args.videos == 'skip' or not ffmpeg:
        issue('INCOMPLETE', 'VIDEO_DECODE_SKIPPED', 'Full video decode/frame count was not checked')
    for n,(vp,refs) in enumerate(sorted(video_refs.items()),1):
        vr = {'file': str(vp.relative_to(root)), 'references': len(refs)}
        videos_report.append(vr)
        if not vp.is_file() or vp.stat().st_size == 0:
            issue('ERROR', 'VIDEO_MISSING', 'Referenced video missing or empty', file=str(vp))
            continue
        if args.videos == 'skip' or not ffmpeg:
            continue
        print(f'Video {n}/{len(video_refs)}: {vp.name}', flush=True)
        try:
            result = subprocess.run([ffmpeg,'-hide_banner','-nostdin','-v','info','-xerror','-threads','2','-i',str(vp),'-map','0:v:0','-an','-fps_mode','passthrough','-progress','pipe:1','-nostats','-f','null','-'], capture_output=True,text=True,timeout=args.timeout)
            counts = re.findall(r'^frame=(\d+)\s*$', result.stdout, re.M)
            count = int(counts[-1]) if counts else None
            vr.update(decoded_frames=count, returncode=result.returncode)
            if result.returncode or count is None:
                issue('ERROR', 'VIDEO_DECODE', 'Video failed full decode or frame count unavailable', file=str(vp), stderr=result.stderr[-3000:])
                continue
            stream = next((line for line in result.stderr.splitlines() if 'Stream #' in line and 'Video:' in line), '')
            dims = re.search(r'\b(\d{2,5})x(\d{2,5})\b',stream)
            rate = re.search(r'([\d.]+) fps',stream)
            for eid,camera,start,end in refs:
                if end*fps > count+1.1:
                    issue('ERROR', 'VIDEO_TOO_SHORT', 'Decoded frame count cannot cover referenced interval at declared fps', eid, camera=camera, decoded_frames=count)
                if dims and [int(dims[2]),int(dims[1])] != features[camera]['shape'][:2]:
                    issue('ERROR', 'VIDEO_RESOLUTION', 'Resolution differs from metadata', eid, camera=camera)
                if rate and abs(float(rate[1])-fps) > 0.05:
                    issue('ERROR', 'VIDEO_FPS', 'Video fps differs from dataset fps', eid, camera=camera)
            if len(refs)==1 and abs(refs[0][2]) < 1e-6 and abs(count-refs[0][3]*fps) > 1.1:
                issue('WARNING', 'VIDEO_EXTRA_FRAMES', 'Standalone video frame count differs from referenced interval', file=str(vp), decoded_frames=count)
        except subprocess.TimeoutExpired:
            issue('INCOMPLETE', 'VIDEO_TIMEOUT', 'Video decode timed out', file=str(vp))
        except Exception as exc:
            issue('INCOMPLETE', 'VIDEO_CHECK_FAILED', str(exc), file=str(vp))
    if set(info.get('splits',{})) == {'train'}:
        issue('WARNING', 'NO_VALIDATION_SPLIT', 'Only train split declared; split by episode for held-out evaluation, not adjacent frames')
    levels = Counter(f['level'] for f in findings)
    codes = Counter(f['code'] for f in findings)
    report = dict(dataset=str(root), timestamp=datetime.now().isoformat(), python=sys.version, pyarrow=pa.__version__, settings=vars(args)|{'dataset':str(root),'output':str(out)}, counts={'episodes':len(parts),'frames':total,'video_files':len(actual_videos)}, tasks=tasks, severity_counts=dict(levels), issue_counts=dict(codes), numeric_summary=numeric_summary, findings=findings, videos=videos_report)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    fields = sorted({k for r in episodes_report for k in r})
    with (out/'episodes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(episodes_report)
    lines=['# LeRobot dataset audit', '', f'Dataset: {root}', f'Episodes: {len(parts)}; frames: {total}; videos: {len(actual_videos)}', f'Severities: {dict(levels)}', '', '## Finding counts']
    lines += [f'- {k}: {v}' for k,v in codes.most_common()]
    lines += ['', '## Interpretation', 'ERROR = structural/value/read failure. WARNING = review candidate, not automatic rejection. INCOMPLETE = check not performed/completed.', 'No modification was made to source data. Details and frame positions are in report.json; per-episode metrics are in episodes.csv.', 'Joint-jump threshold is a heuristic, not a robot safety limit. Near-static joints can be normal for single-arm tasks.', '', '## Still requires manual review', '- Task success, dropped objects, collisions, operator corrections and termination behavior.', '- Camera identity/orientation, occlusions, blur/exposure, frozen/repeated images and cross-camera synchronization.', '- Actual sensor/action latency and action units/control semantics; timestamps alone cannot prove physical synchronization.', '- Scene/pose diversity and train/validation leakage. Robot joint limits require an authoritative configuration.', '- Full decoding checks video integrity, not image semantic quality or per-frame presentation timestamp alignment.']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    print('\n'+'\n'.join(lines[:6]))
    print('Reports:',out)
    return 2 if levels['ERROR'] else (3 if levels['INCOMPLETE'] else 0)


if __name__ == '__main__':
    sys.exit(main())
