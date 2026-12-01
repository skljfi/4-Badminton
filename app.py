#!/usr/bin/env python3
"""Good-Badminton Web 前端"""

import os, sys, json, time, subprocess, shutil, re, unicodedata, ast, itertools
import math
from datetime import datetime
from pathlib import Path
from flask import Flask, request, jsonify, send_file
from badminton_analysis.runtime import find_executable, h264_encode_args, preferred_h264_encoder, python_executable

PROJECT_ROOT = Path(__file__).resolve().parent
VIDEOS = PROJECT_ROOT / 'videos'
OUTPUTS = PROJECT_ROOT / 'outputs'
TEMPLATES = PROJECT_ROOT / 'templates'
WEIGHTS = PROJECT_ROOT / 'weights'

VIDEOS.mkdir(exist_ok=True)
OUTPUTS.mkdir(exist_ok=True)
TEMPLATES.mkdir(exist_ok=True)

app = Flask(__name__)


def _upload_policy():
    usage = shutil.disk_usage(PROJECT_ROOT)
    free_gb = usage.free / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)
    # Preserve at least 20GB or 5% of the drive. Analysis videos and temporary
    # files can be much larger than highly-compressed AV1/H.265 inputs.
    reserve_gb = max(20.0, total_gb * 0.05)
    storage_limit_gb = max(1, int((free_gb - reserve_gb) / 8))
    configured = os.environ.get('GOOD_BADMINTON_MAX_UPLOAD_GB')
    recommended_gb = min(10, storage_limit_gb)
    requested_gb = max(1, int(configured)) if configured else recommended_gb
    return {
        'max_gb': min(requested_gb, storage_limit_gb),
        'recommended_gb': recommended_gb,
        'storage_limit_gb': storage_limit_gb,
        'free_gb': round(free_gb, 1),
        'reserve_gb': round(reserve_gb, 1),
        'mode': 'configured' if configured else 'automatic',
    }


UPLOAD_POLICY = _upload_policy()
MAX_UPLOAD_GB = UPLOAD_POLICY['max_gb']
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_GB * 1024 * 1024 * 1024

# ── Job store ────────────────────────────────────────────────────────────
jobs = {}
_venv_python = python_executable(PROJECT_ROOT)
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}


def _safe_filename(filename):
    """Keep Unicode names while removing separators and OS-reserved characters."""
    name = unicodedata.normalize('NFKC', Path(filename or '').name).strip()
    name = re.sub(r'[^\w.() -]', '_', name, flags=re.UNICODE).rstrip('. ')
    return name


def _video_path(video_name):
    """Resolve a user-selected video without allowing path traversal."""
    if not isinstance(video_name, str) or Path(video_name).name != video_name:
        return None
    path = VIDEOS / video_name
    if path.suffix.lower() not in VIDEO_EXTENSIONS or not path.is_file():
        return None
    return path


def _safe_output_path(video_name, subpath=''):
    if (not isinstance(video_name, str) or not video_name or video_name in {'.', '..'}
            or Path(video_name).name != video_name):
        return None
    base = (OUTPUTS / Path(video_name).stem).resolve()
    target = (base / subpath).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return None
    return target


def _tail(path, max_chars=4000):
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as handle:
            return handle.read()[-max_chars:]
    except OSError:
        return ''


def _probe_duration(path):
    ffprobe = find_executable('ffprobe')
    if not ffprobe:
        return None
    try:
        result = subprocess.run(
            [ffprobe, '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=noprint_wrappers=1:nokey=1', str(path)],
            capture_output=True, text=True, timeout=8,
        )
        duration = float(result.stdout.strip())
        return duration if duration > 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _processing_estimate(duration_sec):
    if not duration_sec:
        return None
    # Hybrid benchmark on this host: parallel inference ~= 1.03x source
    # duration; include proxy, rendering and charts in the displayed range.
    return {
        'low_min': max(1, round(duration_sec * 1.2 / 60)),
        'high_min': max(1, round(duration_sec * 1.5 / 60)),
        'benchmark_factor': 1.3,
        'strategy': 'hybrid',
    }


PLAYER_SLOTS = ('N0', 'N1', 'F0', 'F1')


def _identity_mapping(clicks, players, max_distance):
    """Map target P1-P4 clicks to unique currently detected source slots."""
    available = [(slot, (players.get(slot) or {}).get('image')) for slot in PLAYER_SLOTS]
    available = [(slot, point) for slot, point in available if point and len(point) >= 2]
    if len(clicks) != 4 or len(available) < 4:
        return None
    best = min(
        itertools.permutations(available, 4),
        key=lambda ordered: sum(math.hypot(float(clicks[index][0]) - float(item[1][0]),
                                           float(clicks[index][1]) - float(item[1][1]))
                                for index, item in enumerate(ordered)),
    )
    distances = [math.hypot(float(clicks[index][0]) - float(item[1][0]),
                            float(clicks[index][1]) - float(item[1][1]))
                 for index, item in enumerate(best)]
    if any(distance > max_distance for distance in distances):
        return None
    return {target: best[index][0] for index, target in enumerate(PLAYER_SLOTS)}


def _point_in_polygon(point, polygon):
    x, y = float(point[0]), float(point[1])
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = float(previous[0]), float(previous[1])
        x2, y2 = float(current[0]), float(current[1])
        if ((y1 > y) != (y2 > y)) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-9) + x1:
            inside = not inside
        previous = current
    return inside


def _rewrite_detection_records(path, transform):
    records = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                records.append(transform(json.loads(line)))
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(',', ':')) + '\n')
    os.replace(temporary, path)
    return len(records)


def _refresh_position_charts(save_dir, fps):
    from badminton_analysis.visualization.player_positions_zh import analyze_player_positions
    analyze_player_positions(str(save_dir / 'detections.jsonl'),
                             str(save_dir / 'position_visualizations'), fps=fps)


def _result_payload(video_path):
    stem = video_path.stem
    save_dir = OUTPUTS / stem
    video = save_dir / f'detect_{stem}.mp4'
    if not video.is_file():
        return None
    rally_count = 0
    rallies = []
    try:
        with open(save_dir / 'rally_segments.json', encoding='utf-8') as handle:
            rallies = json.load(handle).get('rallies', [])
            rally_count = len(rallies)
    except (OSError, ValueError, TypeError):
        pass
    analysis_stale = (save_dir / 'analysis_stale.json').exists()
    export_files = []
    style_labels = {
        '01_original': '原始画面',
        '02_ai_annotated': 'AI标注',
        '03_tactical_review_vertical': '竖屏复盘',
    }
    exports_root = save_dir / 'exports'
    if exports_root.exists():
        for path in sorted(exports_root.rglob('*.mp4'), key=lambda item: item.stat().st_mtime, reverse=True):
            relative = path.relative_to(save_dir).as_posix()
            style_dir = path.relative_to(exports_root).parts[0] if path.relative_to(exports_root).parts else ''
            export_files.append({
                'name': path.name,
                'style': style_labels.get(style_dir, style_dir),
                'mode': path.parent.name,
                'size_mb': round(path.stat().st_size / 1024 / 1024, 1),
                'url': f'/api/output/{stem}/{relative}?v={path.stat().st_mtime_ns}',
            })
    metadata = {}
    match_format = {}
    try:
        with open(save_dir / 'metadata.json', encoding='utf-8') as handle:
            metadata = json.load(handle)
            match_format = metadata.get('match_format', {})
    except (OSError, ValueError, TypeError):
        pass
    focus_counts = {'N0': 0, 'N1': 0, 'F0': 0, 'F1': 0}
    pair_keys = [','.join(pair) for pair in itertools.combinations(('N0', 'N1', 'F0', 'F1'), 2)]
    pair_both = {key: 0 for key in pair_keys}
    pair_both_frames = {key: [] for key in pair_keys}
    detection_rows = 0
    try:
        with open(save_dir / 'detections.jsonl', encoding='utf-8') as handle:
            for line in handle:
                record = json.loads(line)
                detection_rows += 1
                for slot in focus_counts:
                    if ((record.get('players', {}).get(slot) or {}).get('court')):
                        focus_counts[slot] += 1
                players = record.get('players', {})
                for key in pair_keys:
                    pair = tuple(key.split(','))
                    if all((players.get(slot) or {}).get('court') for slot in pair):
                        pair_both[key] += 1
                        pair_both_frames[key].append(int(record.get('frame', 0)))
    except (OSError, ValueError, TypeError):
        pass
    present = [slot for slot in ('N0', 'N1', 'F0', 'F1') if focus_counts[slot]]
    active = list(('N0', 'N1', 'F0', 'F1')) if len(present) >= 3 else present
    focuses = [{'id': slot, 'label': f'焦点 {index}', 'samples': focus_counts[slot]}
               for index, slot in enumerate(active, 1)]
    pair_quality = {}
    for key, value in pair_both.items():
        frame_set = set(pair_both_frames[key])
        rally_quality = []
        for rally in rallies:
            start, end = int(rally['start_frame']), int(rally['end_frame'])
            total = max(1, end - start + 1)
            both = sum(frame in frame_set for frame in range(start, end + 1))
            rally_quality.append({'id': int(rally['id']), 'coverage': round(both / total, 3)})
        eligible_rallies = [item['id'] for item in rally_quality if item['coverage'] >= .30]
        pair_quality[key] = {
            'coverage': round(value / max(1, detection_rows), 3),
            'eligible': bool(eligible_rallies),
            'eligible_rallies': eligible_rallies,
            'rallies': rally_quality,
            'both_frames': value,
        }
    original_corners = None
    try:
        with open(save_dir / 'court_annotations.txt', encoding='utf-8-sig') as handle:
            original_corners = ast.literal_eval(handle.readline().split('=', 1)[1])
    except (OSError, ValueError, SyntaxError, IndexError):
        pass
    team_layout = '12-34'
    try:
        layout_data = json.loads((save_dir / 'team_layout.json').read_text(encoding='utf-8'))
        if layout_data.get('layout') in {'12-34', '13-24', '14-23'}:
            team_layout = layout_data['layout']
    except (OSError, ValueError, TypeError):
        pass
    identity_correction = None
    exclusion_zones = []
    try:
        identity_correction = json.loads((save_dir / 'identity_correction.json').read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        pass
    try:
        exclusion_zones = json.loads((save_dir / 'person_exclusion_zones.json').read_text(encoding='utf-8')).get('polygons', [])
    except (OSError, ValueError, TypeError):
        pass
    return {
        'video_name': stem,
        'output_video': f'/api/output/{stem}/detect_{stem}.mp4',
        'detections': f'/api/output/{stem}/detections.jsonl',
        'heatmap': f'/api/output/{stem}/position_visualizations/heatmaps/match_heatmap.png',
        'scatter': f'/api/output/{stem}/position_visualizations/scatter_plots/match_scatter.png',
        'preview': f'/api/output/{stem}/auto_court_preview.png',
        'rally_count': rally_count,
        'rallies': rallies,
        'match_format': match_format,
        'focuses': focuses,
        'fps': metadata.get('video', {}).get('fps', 30),
        'court': metadata.get('court', {}),
        'original_corners': original_corners,
        'pair_quality': pair_quality,
        'team_layout': team_layout,
        'identity_correction': identity_correction,
        'exclusion_zones': exclusion_zones,
        'analysis_stale': analysis_stale,
        'exports': export_files,
    }


# ═══════════════════════════════════════════════════════════════════════════
# API Routes
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/api/videos')
def api_videos():
    """列出所有视频和对应的分析结果"""
    videos = []
    paths = sorted((p for p in VIDEOS.iterdir()
                    if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS), key=lambda p: p.name.lower())
    for p in paths:
        name = p.stem
        out_dir = OUTPUTS / name
        has_result = (out_dir / 'detections.jsonl').exists()
        has_annotations = (out_dir / 'court_annotations.txt').exists()
        duration_sec = _probe_duration(p)
        videos.append({
            'name': name,
            'filename': p.name,
            'size_mb': round(p.stat().st_size / 1024 / 1024, 1),
            'has_result': has_result,
            'has_annotations': has_annotations,
            'ready_to_analyze': has_annotations and (TEMPLATES / f'_auto_{name}.png').exists(),
            'duration_sec': round(duration_sec, 1) if duration_sec else None,
            'processing_estimate': _processing_estimate(duration_sec),
            'output_dir': str(out_dir) if has_result else None,
        })
    return jsonify(videos)


@app.route('/api/results/<video_name>')
def api_results(video_name):
    video_path = _video_path(video_name)
    if not video_path:
        return jsonify({'error': '视频不存在'}), 404
    result = _result_payload(video_path)
    if not result:
        return jsonify({'error': '分析结果不存在'}), 404
    return jsonify(result)


@app.route('/api/team-layout', methods=['POST'])
def api_team_layout():
    data = request.get_json(silent=True) or {}
    video_path = _video_path(data.get('video'))
    if not video_path:
        return jsonify({'error': '视频不存在'}), 404
    layout = data.get('layout')
    layouts = {
        '12-34': [['N0', 'N1'], ['F0', 'F1']],
        '13-24': [['N0', 'F0'], ['N1', 'F1']],
        '14-23': [['N0', 'F1'], ['N1', 'F0']],
    }
    if layout not in layouts:
        return jsonify({'error': '无效的分队组合'}), 400
    save_dir = OUTPUTS / video_path.stem
    save_dir.mkdir(exist_ok=True)
    (save_dir / 'team_layout.json').write_text(
        json.dumps({'layout': layout, 'pairs': layouts[layout]}, ensure_ascii=False, indent=2),
        encoding='utf-8')
    return jsonify({'ok': True, 'layout': layout, 'pairs': layouts[layout]})


@app.route('/api/player-corrections', methods=['POST'])
def api_player_corrections():
    data = request.get_json(silent=True) or {}
    video_path = _video_path(data.get('video'))
    if not video_path:
        return jsonify({'error': '视频不存在'}), 404
    save_dir = OUTPUTS / video_path.stem
    detections_path = save_dir / 'detections.jsonl'
    if not detections_path.exists():
        return jsonify({'error': '请先完成AI分析'}), 400
    try:
        metadata = json.loads((save_dir / 'metadata.json').read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        metadata = {}
    fps = float(metadata.get('video', {}).get('fps') or 30)
    width = int(metadata.get('video', {}).get('width') or 1)
    height = int(metadata.get('video', {}).get('height') or 1)
    action = data.get('action')
    backup_path = save_dir / 'detections_before_player_corrections.jsonl'

    if action == 'reset':
        if not backup_path.exists():
            return jsonify({'error': '没有可恢复的人物校正备份'}), 400
        shutil.copy2(backup_path, detections_path)
        (save_dir / 'identity_correction.json').unlink(missing_ok=True)
        (save_dir / 'person_exclusion_zones.json').unlink(missing_ok=True)
        _refresh_position_charts(save_dir, fps)
        (save_dir / 'analysis_stale.json').write_text(
            json.dumps({'reason': 'player_corrections_reset', 'time': time.time()}), encoding='utf-8')
        return jsonify({'ok': True, 'action': action})

    if action in {'identity', 'exclusion'} and not backup_path.exists():
        shutil.copy2(detections_path, backup_path)

    if action == 'identity':
        clicks = data.get('points') or []
        try:
            frame = max(1, int(round(float(data.get('time_sec', 0)) * fps)))
            clicks = [[float(point[0]), float(point[1])] for point in clicks]
        except (TypeError, ValueError, IndexError):
            return jsonify({'error': '身份点击坐标格式错误'}), 400
        nearest = None
        with detections_path.open('r', encoding='utf-8') as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if nearest is None or abs(int(record.get('frame', 0)) - frame) < abs(int(nearest.get('frame', 0)) - frame):
                    nearest = record
        mapping = _identity_mapping(clicks, (nearest or {}).get('players', {}),
                                    max(45.0, math.hypot(width, height) * .10))
        if not mapping:
            return jsonify({'error': '该帧没有四名清晰且可区分的球员，请换到四人同时可见的帧'}), 400
        try:
            previous_mapping = json.loads(
                (save_dir / 'identity_correction.json').read_text(encoding='utf-8')).get('mapping', {})
        except (OSError, ValueError, TypeError):
            previous_mapping = {}
        persisted_mapping = {
            target: previous_mapping.get(current_source, current_source)
            for target, current_source in mapping.items()
        }

        def remap(record):
            players = record.get('players', {})
            original = {slot: dict(players.get(slot) or {}) for slot in PLAYER_SLOTS}
            for target, source in mapping.items():
                players[target] = original[source]
            players['upper'] = dict(players['N0'])
            players['lower'] = dict(players['F0'])
            return record

        count = _rewrite_detection_records(detections_path, remap)
        correction = {'mapping': persisted_mapping, 'time_sec': float(data.get('time_sec', 0)),
                      'frame': frame, 'points': clicks, 'updated_at': time.time()}
        (save_dir / 'identity_correction.json').write_text(
            json.dumps(correction, ensure_ascii=False, indent=2), encoding='utf-8')
    elif action == 'exclusion':
        try:
            polygon = [[float(point[0]), float(point[1])] for point in (data.get('points') or [])]
        except (TypeError, ValueError, IndexError):
            return jsonify({'error': '排除区域坐标格式错误'}), 400
        if len(polygon) < 3 or any(x < 0 or y < 0 or x >= width or y >= height for x, y in polygon):
            return jsonify({'error': '排除区域至少需要3个有效点'}), 400
        zones_path = save_dir / 'person_exclusion_zones.json'
        try:
            zones = json.loads(zones_path.read_text(encoding='utf-8'))
        except (OSError, ValueError, TypeError):
            zones = {'polygons': []}
        zones.setdefault('polygons', []).append(polygon)
        zones.update({'width': width, 'height': height, 'updated_at': time.time()})
        zones_path.write_text(json.dumps(zones, ensure_ascii=False, indent=2), encoding='utf-8')

        def exclude(record):
            players = record.get('players', {})
            for slot in PLAYER_SLOTS:
                player = players.get(slot) or {}
                point = player.get('image')
                if point and _point_in_polygon(point, polygon):
                    players[slot] = {'image': None, 'court': None, 'speed': None,
                                     'predicted': False, 'hands': {'left': None, 'right': None}}
            players['upper'] = dict(players.get('N0') or {})
            players['lower'] = dict(players.get('F0') or {})
            return record

        count = _rewrite_detection_records(detections_path, exclude)
        correction = {'polygon': polygon, 'zone_count': len(zones['polygons'])}
    else:
        return jsonify({'error': '未知校正类型'}), 400

    _refresh_position_charts(save_dir, fps)
    (save_dir / 'analysis_stale.json').write_text(
        json.dumps({'reason': 'player_corrections_changed', 'time': time.time()}), encoding='utf-8')
    return jsonify({'ok': True, 'action': action, 'records': count, 'correction': correction})


@app.route('/api/upload', methods=['POST'])
def api_upload():
    """上传视频"""
    file = request.files.get('file')
    if not file:
        return jsonify({'error': '没有文件'}), 400
    name = _safe_filename(file.filename)
    if not name or name in {'.', '..'}:
        return jsonify({'error': '空文件名'}), 400
    if Path(name).suffix.lower() not in VIDEO_EXTENSIONS:
        return jsonify({'error': '不支持的文件格式'}), 400
    save_path = VIDEOS / name
    file.save(str(save_path))
    return jsonify({'ok': True, 'filename': name, 'size_mb': round(save_path.stat().st_size / 1024 / 1024, 1)})


@app.route('/api/detect', methods=['POST'])
def api_detect():
    """自动检测球场边界"""
    data = request.get_json(silent=True) or {}
    video_name = data.get('video')
    if not video_name:
        return jsonify({'error': '缺少 video 参数'}), 400

    video_path = _video_path(video_name)
    if not video_path:
        return jsonify({'error': '视频不存在'}), 404

    save_dir = OUTPUTS / video_path.stem
    save_dir.mkdir(exist_ok=True)

    cmd = [_venv_python, str(PROJECT_ROOT / 'court_detect.py'), str(video_path), str(save_dir)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace',
                           timeout=60, cwd=str(PROJECT_ROOT))

        # 找到 JSON 块的起止位置
        stdout = r.stdout
        json_start = stdout.rfind('{')
        if json_start >= 0:
            result = json.loads(stdout[json_start:])
            # Detection only proposes corners. Persist them after the user has
            # reviewed/adjusted and explicitly confirmed in the browser.
            annotations = save_dir / 'court_annotations.txt'
            if annotations.exists():
                annotations.unlink()
            return jsonify(result)

        return jsonify({
            'success': False,
            'error': '无法解析球场检测输出',
            'stdout': r.stdout[-500:],
            'stderr': r.stderr[-500:],
        }), 500
    except subprocess.TimeoutExpired:
        return jsonify({'success': False, 'error': '球场检测超时'}), 500
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/manual-annotate', methods=['POST'])
def api_manual_annotate():
    """保存手动标注的球场角点，并生成预览图"""
    data = request.get_json(silent=True) or {}
    video_name = data.get('video')
    points = data.get('points', data.get('corners'))
    reference_corners = data.get('reference_corners')

    video_path = _video_path(video_name)
    if not video_path:
        return jsonify({'error': '所选视频已不存在，请刷新页面后重新选择'}), 404
    if not points or len(points) < 2 or len(points) > 4:
        return jsonify({'error': '请标记2至4个可见角点'}), 400

    import cv2
    import numpy as np
    from badminton_analysis.image_io import read_image, write_image

    save_dir = OUTPUTS / video_path.stem
    save_dir.mkdir(exist_ok=True)

    # 查找模板图片
    template = TEMPLATES / f'_auto_{video_path.stem}.png'
    if not template.exists():
        for t in TEMPLATES.iterdir():
            if t.stem.startswith(f'_auto_{video_path.stem}'):
                template = t
                break
        else:
            return jsonify({'error': '找不到模板图'}), 400

    img = read_image(template)
    if img is None:
        return jsonify({'error': '无法读取模板图'}), 400

    h, w = img.shape[:2]

    # 计算 ROI
    try:
        pts = np.asarray(points, dtype=np.float32)
    except (TypeError, ValueError):
        return jsonify({'error': '角点坐标格式错误'}), 400
    if (pts.shape != (len(points), 2) or not np.isfinite(pts).all()
            or (pts[:, 0] < 0).any() or (pts[:, 0] >= w).any()
            or (pts[:, 1] < 0).any() or (pts[:, 1] >= h).any()):
        return jsonify({'error': '角点必须位于模板图片范围内'}), 400
    inferred = len(points) < 4
    if len(points) == 4:
        # Accept four complete corners in arbitrary order.
        by_y = sorted(pts.tolist(), key=lambda point: (point[1], point[0]))
        top = sorted(by_y[:2], key=lambda point: point[0])
        bottom = sorted(by_y[2:], key=lambda point: point[0])
        corners = [top[0], top[1], bottom[1], bottom[0]]
    else:
        try:
            reference = np.asarray(reference_corners, dtype=np.float32)
        except (TypeError, ValueError):
            reference = np.empty((0, 2), dtype=np.float32)
        if reference.shape != (4, 2) or not np.isfinite(reference).all():
            reference = np.asarray([
                [w * .35, h * .44], [w * .66, h * .44],
                [w * .81, h * .92], [w * .19, h * .92],
            ], dtype=np.float32)
        # Match visible clicks to the nearest unique corners in the suggested
        # court, then transform the complete reference court.
        norm = max(1.0, float(np.hypot(w, h)))
        assignment = min(
            itertools.permutations(range(4), len(points)),
            key=lambda indices: sum(np.linalg.norm(pts[i] - reference[index]) / norm
                                    for i, index in enumerate(indices)),
        )
        source = reference[list(assignment)]
        if len(points) == 3:
            matrix = cv2.getAffineTransform(source.astype(np.float32), pts.astype(np.float32))
        else:
            source_vector = source[1] - source[0]
            target_vector = pts[1] - pts[0]
            source_length = float(np.linalg.norm(source_vector))
            target_length = float(np.linalg.norm(target_vector))
            if source_length < 1 or target_length < 1:
                return jsonify({'error': '两个标记点距离过近，无法补全球场'}), 400
            scale = target_length / source_length
            source_angle = np.arctan2(source_vector[1], source_vector[0])
            target_angle = np.arctan2(target_vector[1], target_vector[0])
            angle = target_angle - source_angle
            cosine, sine = np.cos(angle) * scale, np.sin(angle) * scale
            linear = np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float32)
            translation = pts[0] - linear @ source[0]
            matrix = np.column_stack([linear, translation])
        homogeneous = np.column_stack([reference, np.ones(4, dtype=np.float32)])
        completed = (matrix @ homogeneous.T).T
        completed[:, 0] = np.clip(completed[:, 0], 0, w - 1)
        completed[:, 1] = np.clip(completed[:, 1], 0, h - 1)
        corners = completed.tolist()
    corners = [[int(round(x)), int(round(y))] for x, y in corners]
    pts = np.asarray(corners, dtype=np.float32)
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    pad_x = (x_max - x_min) * 0.2
    pad_y = (y_max - y_min) * 0.2
    roi = [(max(0, int(x_min - pad_x)), max(0, int(y_min - pad_y))),
           (min(w, int(x_max + pad_x)), min(h, int(y_max + pad_y)))]

    # order: top-left, top-right, bottom-right, bottom-left
    top_y = (pts[0][1] + pts[1][1]) / 2
    bottom_y = (pts[2][1] + pts[3][1]) / 2
    mid_height = int((top_y + bottom_y) / 2)

    # 写入标注文件
    with open(str(save_dir / 'court_annotations.txt'), 'w') as f:
        f.write(f"corners={corners}\n")
        f.write(f"roi_corners={roi}\n")
        f.write(f"mid_height={mid_height}\n")
    reanalysis_required = (save_dir / 'detections.jsonl').exists()
    if reanalysis_required:
        (save_dir / 'analysis_stale.json').write_text(
            json.dumps({'reason': 'court_annotations_changed', 'time': time.time()}), encoding='utf-8')

    # 生成带手动标注的预览图
    preview_img = img.copy()
    # 缩放到合理大小用于预览
    max_dim = 1200
    scale_val = min(1.0, max_dim / max(w, h))
    small = cv2.resize(preview_img, (int(w*scale_val), int(h*scale_val)))
    sc = [(int(x*scale_val), int(y*scale_val)) for x, y in corners]
    sr = [(int(x*scale_val), int(y*scale_val)) for x, y in roi]

    # 画四边形
    cv2.polylines(small, [np.array(sc, dtype=np.int32)], True, (0, 255, 0), 3)
    # 画角点和数字
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)]
    for i, (pt, col) in enumerate(zip(sc, colors)):
        cv2.circle(small, pt, 8, col, -1)
        cv2.putText(small, str(i+1), (pt[0]+12, pt[1]-8), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 2)
    # 画 ROI 框
    if sr:
        cv2.rectangle(small, sr[0], sr[1], (255, 0, 0), 2)

    # 写标题
    cv2.rectangle(small, (0, 0), (small.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(small, "Manual annotation - corners saved", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    preview_path = str(save_dir / 'manual_court_preview.png')
    if not write_image(preview_path, small):
        return jsonify({'error': '无法写入球场预览图'}), 500

    return jsonify({
        'ok': True,
        'corners': corners,
        'roi': roi,
        'mid_height': mid_height,
        'inferred': inferred,
        'reanalysis_required': reanalysis_required,
        'preview_path': f'/api/output/{video_path.stem}/manual_court_preview.png',
    })


@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """启动视频分析（后台子进程）"""
    data = request.get_json(silent=True) or {}
    video_name = data.get('video')
    language = data.get('language', 'zh')
    pose_family = data.get('pose_family', 'yolo-pose')
    analysis_strategy = data.get('analysis_strategy', 'hybrid')

    video_path = _video_path(video_name)
    if not video_path:
        return jsonify({'error': '视频不存在'}), 404

    save_dir = OUTPUTS / video_path.stem
    save_dir.mkdir(exist_ok=True)

    # 检查球场标注
    has_annotations = (save_dir / 'court_annotations.txt').exists()
    has_template = (TEMPLATES / f'_auto_{video_path.stem}.png').exists()

    if not has_annotations or not has_template:
        return jsonify({'error': '请先完成球场检测或手动标注'}), 400

    template_arg = str(TEMPLATES / f'_auto_{video_path.stem}.png') if has_template else str(TEMPLATES / 'demo.png')

    if analysis_strategy == 'hybrid':
        cmd = [
            _venv_python, str(PROJECT_ROOT / 'scripts' / 'hybrid_pipeline.py'),
            '--video-path', str(video_path),
            '--template-path', template_arg,
            '--output-dir', str(save_dir),
            '--language', language,
            '--pose-model', str(WEIGHTS / 'yolo11n-pose.pt'),
            '--ball-model', str(WEIGHTS / 'yolo11s-ball.pt'),
            '--proxy-height', '720',
        ]
    else:
        cmd = [
            _venv_python, str(PROJECT_ROOT / 'main.py'),
            '--video-path', str(video_path),
            '--template-path', template_arg,
            '--output-dir', str(save_dir),
            '--display', 'false',
            '--language', language,
            '--pose-family', pose_family,
            '--yolo-pose-model', str(WEIGHTS / 'yolo11n-pose.pt'),
            '--ball-model', str(WEIGHTS / 'yolo11s-ball.pt'),
            '--visualize-positions', 'true',
            '--performance-stats',
        ]

    job_id = video_path.stem
    current_job = jobs.get(job_id)
    if current_job and current_job.get('status') in ('pending', 'running', 'reencoding'):
        return jsonify({'error': '该视频正在分析中', 'job_id': job_id}), 409

    log_path = save_dir / 'analysis.log'
    jobs[job_id] = {
        'status': 'pending',
        'progress': 0,
        'message': '准备启动...',
        'video_name': video_name,
        'save_dir': str(save_dir),
        'log_path': str(log_path),
        'analysis_strategy': analysis_strategy,
    }

    log_handle = open(log_path, 'w', encoding='utf-8')
    try:
        proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT,
                                text=True, cwd=str(PROJECT_ROOT))
    except Exception:
        log_handle.close()
        raise
    jobs[job_id]['proc'] = proc
    jobs[job_id]['status'] = 'running'

    # 启动进度跟踪线程
    import threading

    def track_progress():
        job = jobs[job_id]
        detections_file = os.path.join(job['save_dir'], 'detections.jsonl')

        # 先从视频获取总帧数
        total_frames = 100  # fallback
        try:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
        except:
            pass

        while job['status'] == 'running' and proc.poll() is None:
            hybrid_status_file = os.path.join(job['save_dir'], 'hybrid_status.json')
            if job.get('analysis_strategy') == 'hybrid' and os.path.exists(hybrid_status_file):
                try:
                    with open(hybrid_status_file, encoding='utf-8') as status_handle:
                        hybrid_status = json.load(status_handle)
                    job['progress'] = int(hybrid_status.get('progress', job['progress']))
                    job['message'] = hybrid_status.get('message', job['message'])
                except (OSError, ValueError, TypeError):
                    pass
            # 通过 detections.jsonl 行数估算进度
            if job.get('analysis_strategy') != 'hybrid' and os.path.exists(detections_file):
                try:
                    with open(detections_file) as f:
                        count = sum(1 for _ in f)
                    pct = min(99, max(0, int(count / total_frames * 100)))
                except:
                    count = 0
                    pct = 0
                job['progress'] = pct
                job['message'] = f'分析中... {count}/{total_frames} 帧'
            time.sleep(1.5)

        proc.wait()
        log_handle.close()

        if proc.returncode == 0:
            job['status'] = 'reencoding'
            job['progress'] = 99
            job['message'] = '正在转码为浏览器兼容格式...'

            # FFmpeg 转码为 H.264（浏览器兼容）
            vs = video_path.stem
            sd = str(save_dir)
            raw_video = os.path.join(sd, f'detect_{vs}.mp4')
            h264_video = os.path.join(sd, f'detect_{vs}_h264.mp4')
            ffmpeg_bin = find_executable('ffmpeg')

            try:
                if not ffmpeg_bin:
                    raise RuntimeError('ffmpeg not found')
                subprocess.run([
                    ffmpeg_bin, '-y', '-i', raw_video,
                    *h264_encode_args(23), '-movflags', '+faststart', h264_video,
                ], check=True, capture_output=True, timeout=300)
                # 用 H.264 版本替换
                if os.path.exists(h264_video) and os.path.getsize(h264_video) > 0:
                    os.replace(h264_video, raw_video)
            except Exception as e:
                print(f'FFmpeg re-encode failed: {e}, using original video')
                # 即使转码失败也继续，原始视频可能在某些播放器能播放

            job['status'] = 'completed'
            job['progress'] = 100
            job['message'] = '分析完成!'

            # 收集结果
            vs = video_path.stem
            sd = str(save_dir)
            pos_dir = os.path.join(sd, 'position_visualizations')
            rally_file = os.path.join(sd, 'rally_segments.json')
            rally_count = 0
            if os.path.exists(rally_file):
                try:
                    with open(rally_file) as rf:
                        rally_count = len(json.load(rf).get('rallies', []))
                except:
                    pass

            job['result'] = _result_payload(video_path)
        else:
            job['status'] = 'error'
            job['message'] = f'分析失败 (exit={proc.returncode})'
            job['error'] = _tail(log_path)

    threading.Thread(target=track_progress, daemon=True).start()
    return jsonify({'ok': True, 'job_id': job_id})


@app.route('/api/status/<job_id>')
def api_status(job_id):
    """查询分析进度"""
    job = jobs.get(job_id)
    if not job:
        return jsonify({'status': 'not_found'}), 404
    return jsonify({
        'status': job.get('status'),
        'progress': job.get('progress', 0),
        'message': job.get('message', ''),
        'result': job.get('result'),
        'error': job.get('error'),
    })


@app.route('/api/clip', methods=['POST'])
def api_clip():
    """生成回合剪辑视频"""
    data = request.get_json(silent=True) or {}
    video_name = data.get('video')
    mode = data.get('mode', 'highlights')
    clip_style = data.get('style', data.get('source', 'original'))
    overwrite = bool(data.get('overwrite', False))
    focus_pair = data.get('pair') or 'N0,N1'
    if mode not in {'highlights', 'clips'}:
        return jsonify({'error': '不支持的剪辑模式'}), 400
    if clip_style not in {'original', 'annotated', 'review'}:
        return jsonify({'error': '不支持的导出风格'}), 400
    valid_pairs = {','.join(pair) for pair in itertools.combinations(('N0', 'N1', 'F0', 'F1'), 2)}
    if focus_pair not in valid_pairs:
        return jsonify({'error': '只能选择同队焦点组合'}), 400
    try:
        padding = max(0.0, min(10.0, float(data.get('padding', 1.5))))
    except (TypeError, ValueError):
        return jsonify({'error': '剪辑留白时间无效'}), 400

    video_path = _video_path(video_name)
    if not video_path:
        return jsonify({'error': '视频不存在'}), 404
    save_dir = OUTPUTS / video_path.stem
    rally_file = save_dir / 'rally_segments.json'

    if not rally_file.exists():
        return jsonify({'error': '还没有回合检测数据，请先运行分析'}), 400
    with open(rally_file, encoding='utf-8-sig') as handle:
        rally_data = json.load(handle)
    if str(rally_data.get('segmentation', '')).endswith('fixed-camera'):
        # Edited fixed-camera clips already contain complete rally boundaries;
        # padding would duplicate several seconds around every hard cut.
        padding = 0.0

    # Numbered style and mode directories keep exported videos self-explanatory
    # while ensuring one style/mode can never overwrite another.
    style_dirs = {
        'original': '01_original',
        'annotated': '02_ai_annotated',
        'review': '03_tactical_review_vertical',
    }
    mode_dir = 'highlights' if mode == 'highlights' else 'rallies'
    clip_output_dir = save_dir / 'exports' / style_dirs[clip_style] / mode_dir
    clip_output_dir.mkdir(parents=True, exist_ok=True)

    # Hybrid analysis keeps timestamps aligned, so final highlights should use
    # the original high-quality source unless the user requests overlays.
    analyzed_video = save_dir / f'detect_{video_path.stem}.mp4'
    if clip_style in {'annotated', 'review'}:
        if not analyzed_video.exists() or analyzed_video.stat().st_size == 0:
            return jsonify({'error': 'AI 标注视频不存在，请先完成分析'}), 400
        detections_file = save_dir / 'detections.jsonl'
        if not detections_file.exists() or detections_file.stat().st_size == 0:
            return jsonify({'error': '逐帧分析数据不存在，无法生成战术标注剪辑'}), 400
        source_video = analyzed_video
    else:
        source_video = video_path

    if clip_style == 'review':
        pair_slots = tuple(focus_pair.split(','))
        both_frame_numbers = set()
        with open(detections_file, encoding='utf-8') as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                players = record.get('players', {})
                if all((players.get(slot) or {}).get('court') for slot in pair_slots):
                    both_frame_numbers.add(int(record.get('frame', 0)))
        eligible_rallies = []
        rally_quality = []
        for rally in rally_data.get('rallies', []):
            start, end = int(rally['start_frame']), int(rally['end_frame'])
            coverage = sum(frame in both_frame_numbers for frame in range(start, end + 1)) / max(1, end - start + 1)
            rally_quality.append({'id': int(rally['id']), 'coverage': round(coverage, 3)})
            if coverage >= .30:
                eligible_rallies.append(int(rally['id']))
        if not eligible_rallies:
            return jsonify({
                'error': '所选同队没有达到质量要求的回合，无法生成可靠战术复盘',
                'rally_quality': rally_quality,
            }), 400

    version_suffix = '' if overwrite else datetime.now().strftime('_%Y%m%d_%H%M%S_%f')[:-3]

    cmd = [
        _venv_python, str(PROJECT_ROOT / 'clip_video.py'),
        '--video-path', str(source_video),
        '--rally-file', str(rally_file),
        '--output-dir', str(clip_output_dir),
        '--mode', mode,
        '--padding', str(padding),
        '--name-suffix', version_suffix,
    ]
    cache_family = 'original' if clip_style == 'original' else 'ai_base'
    cache_version = f'{source_video.stat().st_mtime_ns}_{rally_file.stat().st_mtime_ns}_{padding}'
    segment_cache_dir = save_dir / 'exports' / '_cache' / cache_family / cache_version
    cmd.extend(['--segment-cache-dir', str(segment_cache_dir)])
    if clip_style in {'annotated', 'review'}:
        cmd.extend(['--detections', str(detections_file), '--audio-source', str(video_path)])
        cmd.append('--enhance-annotated' if clip_style == 'annotated' else '--enhance-review')
    if clip_style == 'review':
        cmd.extend(['--min-pair-coverage', '0.30'])
    if clip_style in {'annotated', 'review'}:
        cmd.extend(['--focus-pair', focus_pair])

    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace',
                           timeout=1800, cwd=str(PROJECT_ROOT))
        if r.returncode != 0:
            return jsonify({'error': (r.stderr or r.stdout or '剪辑失败')[-2000:]}), 500
        # Do not echo child output through the Windows console: mixed UTF-8 /
        # GBK terminals can fail while encoding replacement characters even
        # though the clip itself completed successfully.

        # Only return files produced by the requested mode. Do not mix stale
        # highlights and per-rally clips from previous requests.
        if mode == 'highlights':
            clips = [clip_output_dir / f'highlights{version_suffix}.mp4']
        else:
            rally_ids = [int(item['id']) for item in rally_data.get('rallies', [])]
            clips = [clip_output_dir / f'rally_{rally_id:03d}{version_suffix}.mp4'
                     for rally_id in rally_ids]
        clips = [clip for clip in clips if clip.exists() and clip.stat().st_size > 0]
        if not clips:
            return jsonify({'error': '剪辑未生成，请检查回合数据和视频文件'}), 500
        result = {
            'ok': True,
            'mode': mode,
            'style': clip_style,
            'source': clip_style,
            'overwrite': overwrite,
            'pair': focus_pair,
            'eligible_rallies': eligible_rallies if clip_style == 'review' else None,
            'padding': padding,
            'clips': [{
                'name': c.name,
                'url': f'/api/output/{video_path.stem}/exports/{style_dirs[clip_style]}/{mode_dir}/{c.name}?v={c.stat().st_mtime_ns}',
                'size_mb': round(c.stat().st_size / 1024 / 1024, 1),
            } for c in clips],
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/heatmap-compose', methods=['POST'])
def api_heatmap_compose():
    data = request.get_json(silent=True) or {}
    video_path = _video_path(data.get('video'))
    if not video_path:
        return jsonify({'error': '视频不存在'}), 404
    focuses = data.get('focuses') or []
    allowed = {'N0', 'N1', 'F0', 'F1'}
    if not focuses or any(item not in allowed for item in focuses):
        return jsonify({'error': '请至少选择一个有效焦点'}), 400
    focuses = [slot for slot in ('N0', 'N1', 'F0', 'F1') if slot in focuses]
    save_dir = OUTPUTS / video_path.stem
    detections = save_dir / 'detections.jsonl'
    if not detections.is_file():
        return jsonify({'error': '分析数据不存在'}), 404
    focus_key = '_'.join(focuses)
    filename = f'custom_overlay_{focus_key}.png'
    output = save_dir / 'position_visualizations' / 'heatmaps' / filename
    cmd = [_venv_python, str(PROJECT_ROOT / 'scripts' / 'compose_heatmap.py'),
           '--detections', str(detections), '--output', str(output), '--focuses', *focuses]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace',
                            cwd=str(PROJECT_ROOT), timeout=120)
    if result.returncode != 0:
        return jsonify({'error': (result.stderr or result.stdout or '热力图生成失败')[-1500:]}), 500
    return jsonify({'ok': True, 'url': f'/api/output/{video_path.stem}/position_visualizations/heatmaps/{filename}'})


@app.route('/api/output/<video_name>/<path:subpath>')
def serve_output(video_name, subpath):
    """提供输出文件，支持视频 Range 请求"""
    filepath = _safe_output_path(video_name, subpath)
    if not filepath or not filepath.is_file():
        return jsonify({'error': f'文件不存在: {subpath}'}), 404
    if filepath.suffix in ('.mp4', '.webm'):
        return send_file(str(filepath), mimetype='video/mp4', conditional=True)
    if filepath.suffix == '.jsonl':
        return send_file(str(filepath), mimetype='application/x-ndjson', conditional=True)
    return send_file(str(filepath), conditional=True)


@app.route('/api/template/<video_name>')
def serve_template_image(video_name):
    """提供模板图片（用于手动标注）"""
    if Path(video_name).name != video_name:
        return jsonify({'error': '非法视频名称'}), 400
    template = TEMPLATES / f'_auto_{video_name}.png'
    if template.exists():
        return send_file(str(template))
    # fallback: 尝试其他格式
    for t in TEMPLATES.iterdir():
        if t.stem.startswith(f'_auto_{video_name}'):
            return send_file(str(t))
    return jsonify({'error': '模板不存在'}), 404


@app.route('/api/output/<video_name>/<path:subpath>', methods=['DELETE'])
def delete_output(video_name, subpath):
    """删除某个输出文件或整个输出目录"""
    filepath = _safe_output_path(video_name, subpath)
    if not filepath:
        return jsonify({'error': '非法路径'}), 400
    if filepath.is_dir():
        shutil.rmtree(str(filepath))
    elif filepath.exists():
        filepath.unlink()
    return jsonify({'ok': True})


@app.route('/api/output/<video_name>', methods=['DELETE'])
def delete_output_directory(video_name):
    filepath = _safe_output_path(video_name)
    if not filepath:
        return jsonify({'error': '非法路径'}), 400
    if filepath.is_dir():
        shutil.rmtree(filepath)
    return jsonify({'ok': True})


@app.route('/api/diagnostics')
def api_diagnostics():
    """Report whether the local runtime is ready before a long analysis."""
    models = {
        'ball': WEIGHTS / 'yolo11s-ball.pt',
        'pose': WEIGHTS / 'yolo11n-pose.pt',
    }
    cuda = {'available': False, 'device': None}
    try:
        import torch
        cuda['available'] = bool(torch.cuda.is_available())
        if cuda['available']:
            cuda['device'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return jsonify({
        'python': _venv_python,
        'ffmpeg': find_executable('ffmpeg'),
        'ffprobe': find_executable('ffprobe'),
        'models': {name: path.is_file() for name, path in models.items()},
        'cuda': cuda,
        'video_encoder': preferred_h264_encoder(),
        'max_upload_gb': MAX_UPLOAD_GB,
        'upload_policy': UPLOAD_POLICY,
        'processing_benchmark': {
            'hardware': 'RTX 5060 Ti 16GB',
            'profile': '720p players + original shuttlecock, 30fps',
            'measured_parallel_factor': 1.03,
            'estimate_range': [1.2, 1.5],
            'full_mode_range': [1.8, 2.4],
        },
        'ready': bool(find_executable('ffmpeg') and models['ball'].is_file()),
    })


# ═══════════════════════════════════════════════════════════════════════════
# Static page
# ═══════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    return (PROJECT_ROOT / 'web_ui.html').read_text(encoding='utf-8')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=5050)
    p.add_argument('--host', default='127.0.0.1')
    args = p.parse_args()

    print(f"Good Badminton Web UI: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
