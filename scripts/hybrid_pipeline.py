"""Hybrid analysis: 720p players + original-resolution shuttlecock."""

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from merge_analysis import merge_records
from badminton_analysis.runtime import ai_compute_device, h264_encode_args, preferred_h264_encoder
from badminton_analysis.image_io import read_image, write_image


def write_status(output_dir, stage, progress, message):
    path = Path(output_dir) / "hybrid_status.json"
    path.write_text(json.dumps({"stage": stage, "progress": progress, "message": message}, ensure_ascii=False), encoding="utf-8")


def read_annotations(path):
    values = {}
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            key, value = line.strip().split("=", 1)
            values[key] = ast.literal_eval(value)
    return values


def write_annotations(path, corners, width, height, roi_corners=None):
    points = [(int(x), int(y)) for x, y in corners]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    pad_x = int((max(xs) - min(xs)) * 0.20)
    pad_y = int((max(ys) - min(ys)) * 0.20)
    if roi_corners and len(roi_corners) == 2:
        roi = [(max(0, int(roi_corners[0][0])), max(0, int(roi_corners[0][1]))),
               (min(width - 1, int(roi_corners[1][0])), min(height - 1, int(roi_corners[1][1])))]
    else:
        roi = [(max(0, min(xs) - pad_x), max(0, min(ys) - pad_y)),
               (min(width - 1, max(xs) + pad_x), min(height - 1, max(ys) + pad_y))]
    mid_height = int((sum(p[1] for p in points[:2]) / 2 + sum(p[1] for p in points[2:]) / 2) / 2)
    Path(path).write_text(f"corners={points}\nroi_corners={roi}\nmid_height={mid_height}\n", encoding="utf-8")


def build_view_template(video_path, user_template, output_path, sample_count=31):
    """Build a stable court-view template for handheld/oblique recordings."""
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    template = cv2.resize(user_template, (width, height))
    frames = []
    for position in np.linspace(0, max(0, total - 1), sample_count, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if len(frames) < 8:
        write_image(output_path, template)
        return 0.75, 'standard'

    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    direct_scores = [float(cv2.matchTemplate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                             template_gray, cv2.TM_CCOEFF_NORMED)[0, 0])
                     for frame in frames]
    # Broadcast footage normally has enough exact main-camera samples to keep
    # the strict threshold. Handheld side/rear footage benefits from a median
    # background that removes players and spectators' motion.
    if float(np.percentile(direct_scores, 90)) >= 0.75:
        write_image(output_path, template)
        return 0.75, 'standard'

    median = np.median(np.stack(frames), axis=0).astype(np.uint8)
    median_gray = cv2.cvtColor(median, cv2.COLOR_BGR2GRAY)
    median_scores = [float(cv2.matchTemplate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                             median_gray, cv2.TM_CCOEFF_NORMED)[0, 0])
                     for frame in frames]
    if float(np.median(median_scores)) < 0.45:
        write_image(output_path, template)
        return 0.75, 'standard'
    # Leave enough headroom for fast player motion, exposure changes and small
    # handheld pans between the sparse calibration samples.
    threshold = max(0.15, min(0.60, min(median_scores) - 0.10))
    write_image(output_path, median)
    return round(float(threshold), 3), 'adaptive'


def scene_cut_rallies(video_path, fps, total_frames, ffmpeg):
    """Use hard cuts as rally boundaries for edited fixed-camera footage."""
    command = [ffmpeg, '-hide_banner', '-i', str(video_path), '-filter:v',
               "select='gt(scene,0.15)',showinfo", '-f', 'null', '-']
    result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, encoding='utf-8', errors='replace')
    cuts = sorted({float(value) for value in re.findall(r'pts_time:([0-9.]+)', result.stderr or '')})
    duration = total_frames / fps
    cuts = [value for value in cuts if 1.0 < value < duration - 1.0]
    # Very close cuts are normally a transition effect. Keep the latter cut so
    # the transition remains with the preceding clip instead of becoming a
    # standalone sub-second rally.
    cleaned = []
    for value in cuts:
        if cleaned and value - cleaned[-1] < 1.5:
            cleaned[-1] = value
        else:
            cleaned.append(value)
    boundaries = [0.0, *cleaned, duration]
    rallies = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end - start < 2.0:
            continue
        start_frame = max(1, int(round(start * fps)) + 1)
        end_frame = min(total_frames, int(round(end * fps)))
        rallies.append({
            'id': len(rallies) + 1,
            'start_frame': start_frame,
            'end_frame': end_frame,
            'start_sec': start_frame / fps,
            'end_sec': end_frame / fps,
        })
    return rallies


def audio_transient_rallies(video_path, fps, total_frames, ffmpeg):
    """Estimate rallies from repeated sharp impacts in fixed-camera footage."""
    command = [ffmpeg, '-loglevel', 'error', '-i', str(video_path), '-vn',
               '-ac', '1', '-ar', '16000', '-f', 's16le', '-']
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if result.returncode != 0 or len(result.stdout) < 32000:
        return []
    audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    sample_rate, hop = 16000, 320  # 20ms
    count = len(audio) // hop
    if count < 100:
        return []
    windows = audio[:count * hop].reshape(count, hop)
    rms = np.sqrt(np.mean(windows * windows, axis=1))
    peak = np.max(np.abs(windows), axis=1)
    crest = peak / (rms + 1e-6)
    score = peak * np.clip(crest / 4.0, 0.5, 3.0)
    threshold = float(np.percentile(score, 95))
    peaks, last = [], -999
    for index in range(1, len(score) - 1):
        if (score[index] >= threshold and score[index] >= score[index - 1]
                and score[index] >= score[index + 1] and index - last >= 8):
            peaks.append(index * hop / sample_rate)
            last = index
    if len(peaks) < 6:
        return []

    groups, current = [], [peaks[0]]
    for value in peaks[1:]:
        if value - current[-1] <= 2.5:
            current.append(value)
        else:
            if len(current) >= 3 and current[-1] - current[0] >= 2.0:
                groups.append(current)
            current = [value]
    if len(current) >= 3 and current[-1] - current[0] >= 2.0:
        groups.append(current)

    duration = total_frames / fps
    rallies = []
    for group in groups:
        start, end = max(0.0, group[0] - .7), min(duration, group[-1] + .8)
        rallies.append({
            'id': len(rallies) + 1,
            'start_frame': max(1, int(round(start * fps)) + 1),
            'end_frame': min(total_frames, int(round(end * fps))),
            'start_sec': start,
            'end_sec': end,
        })
    return rallies


def run_stage(command, log_path):
    with open(log_path, "w", encoding="utf-8") as log:
        return subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def render_shuttle(player_video, merged_jsonl, final_video, source_width, source_height):
    records = {}
    with open(merged_jsonl, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            records[int(record["frame"])] = record.get("shuttlecock", {}).get("image")

    cap = cv2.VideoCapture(str(player_video))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    temp = Path(final_video).with_name("_hybrid_render_temp.mp4")
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    trail = deque(maxlen=24)
    missing = 0
    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1
        point = records.get(frame_index)
        if point:
            scaled = (int(point[0] * width / source_width), int(point[1] * height / source_height))
            trail.append(scaled)
            missing = 0
        else:
            missing += 1
            if missing > 5:
                trail.clear()
        for index, trail_point in enumerate(trail):
            radius = max(2, int(2 + 4 * (index + 1) / max(1, len(trail))))
            cv2.circle(frame, trail_point, radius, (87, 108, 255), -1, cv2.LINE_AA)
        if trail:
            cv2.circle(frame, trail[-1], 6, (0, 220, 255), -1, cv2.LINE_AA)
        writer.write(frame)
    cap.release()
    writer.release()

    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    subprocess.run([ffmpeg, "-y", "-i", str(temp), *h264_encode_args(23),
                    "-movflags", "+faststart", str(final_video)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-path", required=True)
    parser.add_argument("--template-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ball-model", default="weights/yolo11s-ball.pt")
    parser.add_argument("--pose-model", default="weights/yolo11n-pose.pt")
    parser.add_argument("--language", default="zh", choices=["zh", "en"])
    parser.add_argument("--proxy-height", type=int, default=720)
    args = parser.parse_args()

    video = Path(args.video_path).resolve()
    template = Path(args.template_path).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    annotations = read_annotations(output / "court_annotations.txt")

    cap = cv2.VideoCapture(str(video))
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    proxy_width = int(round(source_width * args.proxy_height / source_height / 2) * 2)
    sx, sy = proxy_width / source_width, args.proxy_height / source_height

    proxy = output / "_hybrid_proxy.mp4"
    proxy_template = output / "_hybrid_template.png"
    view_template = output / "_hybrid_view_template.png"
    players_dir, shuttle_dir = output / "_players", output / "_shuttle"
    players_dir.mkdir(exist_ok=True)
    shuttle_dir.mkdir(exist_ok=True)

    write_status(output, "proxy", 2, "正在准备视频...")
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    subprocess.run([ffmpeg, "-y", "-i", str(video), "-vf", f"scale={proxy_width}:{args.proxy_height}",
                    *h264_encode_args(23), "-an",
                    "-movflags", "+faststart", str(proxy)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    template_image = read_image(template)
    if template_image is None:
        raise RuntimeError(f"Unable to read court template: {template}")
    court_threshold, template_mode = build_view_template(proxy, template_image, view_template)
    view_template_image = read_image(view_template)
    if view_template_image is None or not write_image(proxy_template, view_template_image):
        raise RuntimeError(f"Unable to prepare hybrid court template: {view_template}")
    scaled_corners = [(x * sx, y * sy) for x, y in annotations["corners"]]
    scaled_roi = [(x * sx, y * sy) for x, y in annotations.get("roi_corners", [])]
    write_annotations(players_dir / "court_annotations.txt", scaled_corners, proxy_width,
                      args.proxy_height, scaled_roi)
    exclusion_path = output / 'person_exclusion_zones.json'
    if exclusion_path.exists():
        try:
            exclusion_data = json.loads(exclusion_path.read_text(encoding='utf-8'))
            zone_width = float(exclusion_data.get('width') or source_width)
            zone_height = float(exclusion_data.get('height') or source_height)
            zone_sx, zone_sy = proxy_width / max(1, zone_width), args.proxy_height / max(1, zone_height)
            scaled_polygons = [[[float(x) * zone_sx, float(y) * zone_sy] for x, y in polygon]
                               for polygon in exclusion_data.get('polygons', [])]
            (players_dir / 'person_exclusion_zones.json').write_text(
                json.dumps({'polygons': scaled_polygons, 'width': proxy_width,
                            'height': args.proxy_height}, ensure_ascii=False, indent=2),
                encoding='utf-8')
        except (OSError, ValueError, TypeError):
            pass
    identity_path = output / 'identity_correction.json'
    if identity_path.exists():
        shutil.copy2(identity_path, players_dir / 'identity_correction.json')
    shutil.copy2(output / "court_annotations.txt", shuttle_dir / "court_annotations.txt")

    python = sys.executable
    court_depth = (sum(point[1] for point in scaled_corners[2:]) / 2
                   - sum(point[1] for point in scaled_corners[:2]) / 2)
    low_angle = template_mode == 'adaptive' or court_depth / max(1, args.proxy_height) < .42
    pose_imgsz = 1280 if low_angle else 640
    pose_confidence = 0.10 if low_angle else 0.25
    pose_tracking = low_angle
    common = ["--display", "false", "--visualize-positions", "false", "--audio", "false"]
    player_command = [python, str(ROOT / "main.py"), "--video-path", str(proxy),
                      "--template-path", str(proxy_template), "--output-dir", str(players_dir),
                      "--analysis-mode", "players", "--detections-name", "players.jsonl",
                      "--write-video", "true", "--pose-family", "yolo-pose",
                      "--yolo-pose-model", args.pose_model, "--language", args.language,
                      "--player-stats", "false", "--court-trajectory", "false",
                      "--player-trajectories", "false", "--pose-roi", "false",
                      "--court-match-threshold", str(court_threshold),
                      "--court-filter-margin", "0.0",
                      "--pose-imgsz", str(pose_imgsz),
                      "--pose-confidence", str(pose_confidence),
                      "--pose-tracking", "true" if pose_tracking else "false"] + common
    shuttle_command = [python, str(ROOT / "main.py"), "--video-path", str(video),
                       "--template-path", str(view_template), "--output-dir", str(shuttle_dir),
                       "--analysis-mode", "shuttle", "--detections-name", "shuttle.jsonl",
                       "--write-video", "false", "--ball-model", args.ball_model,
                       "--court-match-threshold", str(court_threshold)] + common

    write_status(output, "analysis", 8, "AI 正在分析比赛，请耐心等待...")
    player_proc = run_stage(player_command, output / "hybrid_players.log")
    shuttle_proc = run_stage(shuttle_command, output / "hybrid_shuttle.log")
    player_code, shuttle_code = player_proc.wait(), shuttle_proc.wait()
    if player_code or shuttle_code:
        raise RuntimeError(f"Hybrid stage failed: players={player_code}, shuttle={shuttle_code}")

    write_status(output, "merge", 88, "正在整理分析结果...")
    merged = output / "detections.jsonl"
    merge_records(players_dir / "players.jsonl", shuttle_dir / "shuttle.jsonl", merged)
    player_rally_data = json.loads((players_dir / "rally_segments.json").read_text(encoding="utf-8"))
    rallies = player_rally_data.get('rallies', [])
    if template_mode == 'adaptive' or len(rallies) <= 1:
        cap = cv2.VideoCapture(str(video))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        scene_rallies = scene_cut_rallies(video, source_fps, total_frames, ffmpeg)
        if len(scene_rallies) >= 2:
            player_rally_data['fps'] = source_fps
            player_rally_data['rallies'] = scene_rallies
            player_rally_data['segmentation'] = 'scene-cuts-fixed-camera'
        longest_scene = max((item['end_sec'] - item['start_sec'] for item in scene_rallies), default=0)
        if len(scene_rallies) <= 2 and longest_scene >= total_frames / source_fps * .80:
            audio_rallies = audio_transient_rallies(video, source_fps, total_frames, ffmpeg)
            if len(audio_rallies) >= 3:
                player_rally_data['rallies'] = audio_rallies
                player_rally_data['segmentation'] = 'audio-transients-fixed-camera'
    (output / "rally_segments.json").write_text(
        json.dumps(player_rally_data, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = json.loads((players_dir / "metadata.json").read_text(encoding="utf-8"))
    metadata["video"]["path"] = str(video)
    metadata["video"]["name"] = video.stem
    metadata["analysis_mode"] = "hybrid"
    metadata["hybrid"] = {"proxy_height": args.proxy_height, "players": "proxy", "shuttlecock": "original"}
    metadata["court_view"] = {"template_mode": template_mode, "match_threshold": court_threshold}
    metadata["pose_inference"] = {"imgsz": pose_imgsz, "confidence": pose_confidence,
                                  "tracking": pose_tracking, "low_angle": low_angle}
    metadata["compute"] = {"ai": ai_compute_device(),
                           "video_encoder": preferred_h264_encoder(), "fallback": "cpu"}
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    write_status(output, "render", 92, "正在生成分析视频...")
    player_video = players_dir / f"detect_{proxy.stem}.mp4"
    final_video = output / f"detect_{video.stem}.mp4"
    render_shuttle(player_video, merged, final_video, source_width, source_height)

    write_status(output, "visualize", 97, "正在生成热力图与散点图...")
    if args.language == "en":
        from badminton_analysis.visualization.player_positions_en import analyze_player_positions
    else:
        from badminton_analysis.visualization.player_positions_zh import analyze_player_positions
    analyze_player_positions(str(merged), str(output / "position_visualizations"), fps=metadata["video"]["fps"])
    (output / 'analysis_stale.json').unlink(missing_ok=True)
    write_status(output, "done", 100, "混合分析完成")


if __name__ == "__main__":
    main()
