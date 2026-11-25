"""Hybrid analysis: 720p players + original-resolution shuttlecock."""

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from merge_analysis import merge_records
from badminton_analysis.runtime import ai_compute_device, h264_encode_args, preferred_h264_encoder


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


def write_annotations(path, corners, width, height):
    points = [(int(x), int(y)) for x, y in corners]
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    pad_x = int((max(xs) - min(xs)) * 0.20)
    pad_y = int((max(ys) - min(ys)) * 0.20)
    roi = [(max(0, min(xs) - pad_x), max(0, min(ys) - pad_y)),
           (min(width - 1, max(xs) + pad_x), min(height - 1, max(ys) + pad_y))]
    mid_height = int((sum(p[1] for p in points[:2]) / 2 + sum(p[1] for p in points[2:]) / 2) / 2)
    Path(path).write_text(f"corners={points}\nroi_corners={roi}\nmid_height={mid_height}\n", encoding="utf-8")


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
    players_dir, shuttle_dir = output / "_players", output / "_shuttle"
    players_dir.mkdir(exist_ok=True)
    shuttle_dir.mkdir(exist_ok=True)

    write_status(output, "proxy", 2, "正在准备视频...")
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    subprocess.run([ffmpeg, "-y", "-i", str(video), "-vf", f"scale={proxy_width}:{args.proxy_height}",
                    *h264_encode_args(23), "-an",
                    "-movflags", "+faststart", str(proxy)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    template_image = cv2.imread(str(template))
    cv2.imwrite(str(proxy_template), cv2.resize(template_image, (proxy_width, args.proxy_height)))
    scaled_corners = [(x * sx, y * sy) for x, y in annotations["corners"]]
    write_annotations(players_dir / "court_annotations.txt", scaled_corners, proxy_width, args.proxy_height)
    shutil.copy2(output / "court_annotations.txt", shuttle_dir / "court_annotations.txt")

    python = sys.executable
    common = ["--display", "false", "--visualize-positions", "false", "--audio", "false"]
    player_command = [python, str(ROOT / "main.py"), "--video-path", str(proxy),
                      "--template-path", str(proxy_template), "--output-dir", str(players_dir),
                      "--analysis-mode", "players", "--detections-name", "players.jsonl",
                      "--write-video", "true", "--pose-family", "yolo-pose",
                      "--yolo-pose-model", args.pose_model, "--language", args.language,
                      "--player-stats", "false", "--court-trajectory", "false",
                      "--player-trajectories", "false", "--pose-roi", "false"] + common
    shuttle_command = [python, str(ROOT / "main.py"), "--video-path", str(video),
                       "--template-path", str(template), "--output-dir", str(shuttle_dir),
                       "--analysis-mode", "shuttle", "--detections-name", "shuttle.jsonl",
                       "--write-video", "false", "--ball-model", args.ball_model] + common

    write_status(output, "analysis", 8, "AI 正在分析比赛，请耐心等待...")
    player_proc = run_stage(player_command, output / "hybrid_players.log")
    shuttle_proc = run_stage(shuttle_command, output / "hybrid_shuttle.log")
    player_code, shuttle_code = player_proc.wait(), shuttle_proc.wait()
    if player_code or shuttle_code:
        raise RuntimeError(f"Hybrid stage failed: players={player_code}, shuttle={shuttle_code}")

    write_status(output, "merge", 88, "正在整理分析结果...")
    merged = output / "detections.jsonl"
    merge_records(players_dir / "players.jsonl", shuttle_dir / "shuttle.jsonl", merged)
    shutil.copy2(players_dir / "rally_segments.json", output / "rally_segments.json")
    metadata = json.loads((players_dir / "metadata.json").read_text(encoding="utf-8"))
    metadata["video"]["path"] = str(video)
    metadata["video"]["name"] = video.stem
    metadata["analysis_mode"] = "hybrid"
    metadata["hybrid"] = {"proxy_height": args.proxy_height, "players": "proxy", "shuttlecock": "original"}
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
    write_status(output, "done", 100, "混合分析完成")


if __name__ == "__main__":
    main()
