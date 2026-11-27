#!/usr/bin/env python3
"""
视频剪辑工具：基于 rally_segments.json 裁剪出回合视频。

用法:
  python clip_video.py <video_path> <output_dir> [--mode clips|highlights|timeline]

模式:
  clips      - 每个回合单独输出为独立视频文件
  highlights - 将所有回合拼接为一个集锦视频
  timeline   - 输出回合时间线 JSON（供外部使用）
"""

import json, os, subprocess, sys, tempfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from badminton_analysis.runtime import h264_encode_args, require_executable


def find_ffmpeg():
    return require_executable('ffmpeg')


def run_ffmpeg(command, output_path):
    """Run ffmpeg and fail loudly instead of accepting a partial/stale file."""
    result = subprocess.run(command, capture_output=True, text=True,
                            encoding='utf-8', errors='replace')
    if result.returncode != 0:
        Path(output_path).unlink(missing_ok=True)
        message = (result.stderr or result.stdout or 'ffmpeg failed')[-3000:]
        raise RuntimeError(message)
    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError(f"ffmpeg did not create {output_path}")


SLOTS = ('N0', 'N1', 'F0', 'F1')
SLOT_COLORS = {
    'N0': (0, 245, 255), 'N1': (0, 165, 255),
    'F0': (255, 100, 210), 'F1': (210, 100, 255),
}


def load_detection_records(path):
    if not path:
        return {}
    records = {}
    with open(path, encoding='utf-8-sig') as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[int(record['frame'])] = record
    return records


def translucent_panel(frame, top_left, bottom_right, alpha=0.72):
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, (7, 14, 27), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, top_left, bottom_right, (67, 86, 112), 1, cv2.LINE_AA)


def draw_mini_court(frame, record, x, y, width, height):
    translucent_panel(frame, (x, y), (x + width, y + height), 0.78)
    margin = max(8, width // 12)
    left, top = x + margin, y + margin
    right, bottom = x + width - margin, y + height - margin
    line = (150, 166, 190)
    cv2.rectangle(frame, (left, top), (right, bottom), line, 1, cv2.LINE_AA)
    net_y = (top + bottom) // 2
    cv2.line(frame, (left, net_y), (right, net_y), (220, 230, 240), 2, cv2.LINE_AA)
    service = int((bottom - top) * 1.98 / 13.4)
    cv2.line(frame, (left, net_y - service), (right, net_y - service), line, 1, cv2.LINE_AA)
    cv2.line(frame, (left, net_y + service), (right, net_y + service), line, 1, cv2.LINE_AA)
    center_x = (left + right) // 2
    cv2.line(frame, (center_x, top), (center_x, net_y - service), line, 1, cv2.LINE_AA)
    cv2.line(frame, (center_x, net_y + service), (center_x, bottom), line, 1, cv2.LINE_AA)

    players = record.get('players', {})
    for index, slot in enumerate(SLOTS):
        point = (players.get(slot) or {}).get('court')
        if not point or len(point) < 2:
            continue
        px = int(left + np.clip(float(point[0]) / 6.1, 0, 1) * (right - left))
        py = int(top + np.clip(float(point[1]) / 13.4, 0, 1) * (bottom - top))
        color = SLOT_COLORS[slot]
        cv2.circle(frame, (px, py), max(4, width // 30), color, -1, cv2.LINE_AA)
        cv2.putText(frame, f'P{index + 1}', (px + 5, py - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    max(.32, width / 430), color, 1, cv2.LINE_AA)


def update_rally_metrics(record, previous, distances, grids):
    players = record.get('players', {})
    for slot in SLOTS:
        point = (players.get(slot) or {}).get('court')
        if not point or len(point) < 2:
            continue
        current = (float(point[0]), float(point[1]))
        prior = previous.get(slot)
        if prior is not None:
            movement = float(np.hypot(current[0] - prior[0], current[1] - prior[1]))
            if .01 <= movement <= .30:
                distances[slot] += movement
        previous[slot] = current
        grids[slot].add((int(current[0] / .5), int(current[1] / .5)))


def team_stance(record, first, second):
    players = record.get('players', {})
    a = (players.get(first) or {}).get('court')
    b = (players.get(second) or {}).get('court')
    if not a or not b:
        return '--'
    dx = abs(float(a[0]) - float(b[0])) / 6.1
    dy = abs(float(a[1]) - float(b[1])) / 6.7
    return 'FRONT / BACK' if dy > dx * .85 else 'SIDE / SIDE'


def draw_enhanced_overlay(frame, record, rally_id, histories, distances, grids):
    height, width = frame.shape[:2]
    scale = min(width / 1920, height / 1080)
    players = record.get('players', {})

    # Short, fading foot trajectories reproduce the useful part of the old
    # renderer without leaving long noisy trails over the whole court.
    for slot in SLOTS:
        point = (players.get(slot) or {}).get('image')
        if point and len(point) >= 2:
            histories[slot].append((int(point[0]), int(point[1])))
        history = list(histories[slot])
        color = SLOT_COLORS[slot]
        for index, position in enumerate(history):
            alpha = (index + 1) / max(1, len(history))
            radius = max(2, int((2 + 3 * alpha) * max(.65, scale)))
            faded = tuple(int(component * (.35 + .65 * alpha)) for component in color)
            cv2.circle(frame, position, radius, faded, -1, cv2.LINE_AA)

    panel_w, panel_h = int(270 * max(.72, scale)), int(210 * max(.72, scale))
    panel_x = int(18 * max(.72, scale))
    # Keep broadcast scoreboards and channel logos unobstructed.
    panel_y = max(int(height * .18), int(118 * max(.72, scale)))
    translucent_panel(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), .74)
    font = max(.42, .55 * scale)
    small = max(.35, .44 * scale)
    line_h = max(20, int(27 * max(.72, scale)))
    cv2.putText(frame, f'RALLY {rally_id:02d}  TACTICAL', (panel_x + 12, panel_y + 25),
                cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), 2, cv2.LINE_AA)
    near_state = team_stance(record, 'N0', 'N1')
    far_state = team_stance(record, 'F0', 'F1')
    cv2.putText(frame, f'P1/P2  {near_state}', (panel_x + 12, panel_y + 25 + line_h),
                cv2.FONT_HERSHEY_SIMPLEX, small, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f'P3/P4  {far_state}', (panel_x + 12, panel_y + 25 + line_h * 2),
                cv2.FONT_HERSHEY_SIMPLEX, small, (255, 130, 230), 1, cv2.LINE_AA)
    for index, slot in enumerate(SLOTS):
        row = index // 2
        col = index % 2
        tx = panel_x + 12 + col * panel_w // 2
        ty = panel_y + 25 + line_h * (4 + row * 2)
        area = len(grids[slot]) * .25
        cv2.putText(frame, f'P{index + 1}  {distances[slot]:.1f}m', (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, small, SLOT_COLORS[slot], 1, cv2.LINE_AA)
        cv2.putText(frame, f'area {area:.1f}m2', (tx, ty + line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, small * .9, (215, 225, 235), 1, cv2.LINE_AA)

    court_w, court_h = int(180 * max(.72, scale)), int(300 * max(.72, scale))
    draw_mini_court(frame, record, width - court_w - int(18 * max(.72, scale)),
                    panel_y, court_w, court_h)


def enhance_annotated_clip(input_path, output_path, records, fps, absolute_start_frame,
                           rally_id, rally_start_frame, rally_end_frame):
    cap = cv2.VideoCapture(str(input_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    with tempfile.TemporaryDirectory() as tmp:
        temp_avi = os.path.join(tmp, 'enhanced.mp4')
        writer = cv2.VideoWriter(temp_avi, cv2.VideoWriter_fourcc(*'mp4v'), actual_fps, (width, height))
        histories = {slot: deque(maxlen=max(12, int(actual_fps * .8))) for slot in SLOTS}
        previous = {}
        distances = {slot: 0.0 for slot in SLOTS}
        grids = {slot: set() for slot in SLOTS}
        local_frame = 0
        last_record = None
        last_record_frame = -999
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            absolute_frame = absolute_start_frame + local_frame
            record = records.get(absolute_frame)
            if rally_start_frame <= absolute_frame <= rally_end_frame and record is not None:
                update_rally_metrics(record, previous, distances, grids)
                last_record = record
                last_record_frame = absolute_frame
            # Bridge only very short detector gaps inside the rally. Never
            # leave tactical graphics over replays, celebrations or close-ups.
            show_overlay = (rally_start_frame <= absolute_frame <= rally_end_frame
                            and last_record is not None
                            and absolute_frame - last_record_frame <= 5)
            if show_overlay:
                draw_enhanced_overlay(frame, last_record, rally_id, histories, distances, grids)
            writer.write(frame)
            local_frame += 1
        cap.release()
        writer.release()
        run_ffmpeg([find_ffmpeg(), '-y', '-i', temp_avi, *h264_encode_args(22),
                    '-movflags', '+faststart', str(output_path)], output_path)


def draw_short_trajectories(frame, record, histories):
    players = record.get('players', {})
    for slot in SLOTS:
        point = (players.get(slot) or {}).get('image')
        if point and len(point) >= 2:
            histories[slot].append((int(point[0]), int(point[1])))
        history = list(histories[slot])
        for index, position in enumerate(history):
            alpha = (index + 1) / max(1, len(history))
            color = tuple(int(value * (.3 + .7 * alpha)) for value in SLOT_COLORS[slot])
            cv2.circle(frame, position, max(2, int(2 + alpha * 3)), color, -1, cv2.LINE_AA)


def draw_review_frame(frame, record, rally_id, histories, distances, grids,
                      stance_history, progress, current_speed, max_speed):
    draw_short_trajectories(frame, record, histories)
    canvas = np.zeros((1280, 720, 3), dtype=np.uint8)
    canvas[:] = (8, 12, 20)
    for y in range(1280):
        canvas[y, :, 0] = min(30, 8 + y // 90)

    lime = (65, 245, 205)
    cv2.putText(canvas, '4-BADMINTON  AI RALLY REVIEW', (28, 52),
                cv2.FONT_HERSHEY_SIMPLEX, .78, lime, 2, cv2.LINE_AA)
    cv2.putText(canvas, f'RALLY {rally_id:02d}  |  TACTICAL REPLAY', (29, 91),
                cv2.FONT_HERSHEY_SIMPLEX, .56, (220, 230, 240), 1, cv2.LINE_AA)
    stance = team_stance(record, 'N0', 'N1')
    badge_color = (180, 95, 245) if stance == 'FRONT / BACK' else (40, 175, 245)
    cv2.rectangle(canvas, (530, 67), (695, 106), badge_color, 2, cv2.LINE_AA)
    cv2.putText(canvas, stance, (542, 93), cv2.FONT_HERSHEY_SIMPLEX, .43,
                (255, 255, 255), 1, cv2.LINE_AA)

    video = cv2.resize(frame, (720, 405), interpolation=cv2.INTER_AREA)
    canvas[125:530, :] = video
    cv2.line(canvas, (0, 530), (720, 530), lime, 2, cv2.LINE_AA)

    draw_mini_court(canvas, record, 18, 565, 168, 300)
    translucent_panel(canvas, (202, 565), (702, 865), .86)
    cv2.putText(canvas, 'RALLY METRICS', (222, 600), cv2.FONT_HERSHEY_SIMPLEX,
                .58, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f'P1 / P2   {team_stance(record, "N0", "N1")}', (222, 636),
                cv2.FONT_HERSHEY_SIMPLEX, .46, SLOT_COLORS['N0'], 1, cv2.LINE_AA)
    cv2.putText(canvas, f'P3 / P4   {team_stance(record, "F0", "F1")}', (222, 670),
                cv2.FONT_HERSHEY_SIMPLEX, .46, SLOT_COLORS['F0'], 1, cv2.LINE_AA)
    for index, slot in enumerate(SLOTS):
        row, col = divmod(index, 2)
        x = 222 + col * 236
        y = 720 + row * 70
        cv2.putText(canvas, f'P{index + 1}  DIST {distances[slot]:.1f}m', (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, SLOT_COLORS[slot], 1, cv2.LINE_AA)
        cv2.putText(canvas, f'COVER {len(grids[slot]) * .25:.1f}m2', (x, y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .39, (205, 218, 232), 1, cv2.LINE_AA)
    speed_text = f'{current_speed:.0f} km/h' if current_speed >= 40 else 'DATA LOW'
    max_text = f'{max_speed:.0f} km/h' if max_speed >= 40 else '--'
    cv2.putText(canvas, f'SHUTTLE  {speed_text}    MAX  {max_text}', (222, 842),
                cv2.FONT_HERSHEY_SIMPLEX, .43, lime, 1, cv2.LINE_AA)

    cv2.putText(canvas, 'FORMATION TIMELINE', (22, 915), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (220, 230, 240), 1, cv2.LINE_AA)
    x0, y0, bar_w, bar_h = 22, 938, 676, 44
    cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, y0 + bar_h), (31, 42, 59), -1)
    if stance_history:
        for index, state in enumerate(stance_history):
            left = x0 + int(index / len(stance_history) * bar_w * progress)
            right = x0 + int((index + 1) / len(stance_history) * bar_w * progress)
            color = (180, 95, 245) if state == 'FRONT / BACK' else (40, 175, 245)
            cv2.rectangle(canvas, (left, y0), (max(left + 1, right), y0 + bar_h), color, -1)
    cursor = x0 + int(np.clip(progress, 0, 1) * bar_w)
    cv2.line(canvas, (cursor, y0 - 8), (cursor, y0 + bar_h + 8), (255, 255, 255), 3)
    cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, y0 + bar_h), (95, 112, 138), 1)
    cv2.putText(canvas, 'PURPLE: FRONT/BACK   ORANGE: SIDE/SIDE', (22, 1017),
                cv2.FONT_HERSHEY_SIMPLEX, .39, (175, 190, 208), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'LOCAL AI ANALYSIS  |  VISUAL ESTIMATES ONLY', (116, 1175),
                cv2.FONT_HERSHEY_SIMPLEX, .47, (120, 142, 168), 1, cv2.LINE_AA)
    cv2.putText(canvas, '4-BADMINTON', (247, 1230), cv2.FONT_HERSHEY_SIMPLEX,
                .78, lime, 2, cv2.LINE_AA)
    return canvas


def enhance_review_clip(input_path, output_path, records, fps, absolute_start_frame,
                        rally_id, rally_start_frame, rally_end_frame):
    cap = cv2.VideoCapture(str(input_path))
    actual_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    with tempfile.TemporaryDirectory() as tmp:
        temp_avi = os.path.join(tmp, 'review.mp4')
        writer = cv2.VideoWriter(temp_avi, cv2.VideoWriter_fourcc(*'mp4v'), actual_fps, (720, 1280))
        histories = {slot: deque(maxlen=max(12, int(actual_fps * .8))) for slot in SLOTS}
        previous = {}
        distances = {slot: 0.0 for slot in SLOTS}
        grids = {slot: set() for slot in SLOTS}
        stance_history = []
        previous_ball = None
        max_speed = 0.0
        last_record = None
        last_record_frame = -999
        local_frame = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            absolute_frame = absolute_start_frame + local_frame
            record = records.get(absolute_frame)
            if rally_start_frame <= absolute_frame <= rally_end_frame and record is not None:
                update_rally_metrics(record, previous, distances, grids)
                last_record, last_record_frame = record, absolute_frame
            show = (last_record is not None and rally_start_frame <= absolute_frame <= rally_end_frame
                    and absolute_frame - last_record_frame <= 5)
            if show:
                stance = team_stance(last_record, 'N0', 'N1')
                if stance != '--':
                    stance_history.append(stance)
                ball = (last_record.get('shuttlecock') or {}).get('image')
                speed = 0.0
                if ball and previous_ball is not None:
                    gap = absolute_frame - previous_ball[2]
                    pixels = float(np.hypot(float(ball[0]) - previous_ball[0],
                                            float(ball[1]) - previous_ball[1]))
                    # Only estimate from adjacent detections. Long gaps and
                    # implausible teleports are detector switches, not speed.
                    if 1 <= gap <= 2 and 2 <= pixels <= 180:
                        speed = min(350.0, pixels / gap * actual_fps * .01 * 3.6)
                        max_speed = max(max_speed, speed)
                if ball:
                    previous_ball = (float(ball[0]), float(ball[1]), absolute_frame)
                progress = (local_frame + 1) / total
                canvas = draw_review_frame(frame, last_record, rally_id, histories, distances, grids,
                                           stance_history, progress, speed, max_speed)
            else:
                canvas = np.zeros((1280, 720, 3), dtype=np.uint8)
                video = cv2.resize(frame, (720, 405), interpolation=cv2.INTER_AREA)
                canvas[125:530, :] = video
                cv2.putText(canvas, '4-BADMINTON  AI RALLY REVIEW', (28, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, .78, (65, 245, 205), 2, cv2.LINE_AA)
            writer.write(canvas)
            local_frame += 1
        cap.release()
        writer.release()
        run_ffmpeg([find_ffmpeg(), '-y', '-i', temp_avi, *h264_encode_args(22),
                    '-movflags', '+faststart', str(output_path)], output_path)


def mux_original_audio(video_path, audio_source, start, duration, output_path):
    if not audio_source:
        return
    target = Path(output_path)
    muxed = target.with_name(f'_audio_{target.name}')
    run_ffmpeg([
        find_ffmpeg(), '-y', '-i', str(video_path), '-ss', str(start), '-t', str(duration),
        '-i', str(audio_source), '-map', '0:v:0', '-map', '1:a:0?',
        '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-shortest',
        '-movflags', '+faststart', str(muxed),
    ], muxed)
    os.replace(muxed, target)


def clip_clips(video_path, rallies, output_dir, fps, padding_sec=1.0,
               records=None, enhance_annotated=False, enhance_review=False,
               audio_source=None, name_suffix=''):
    """每个回合单独输出为一个视频文件"""
    os.makedirs(output_dir, exist_ok=True)
    ffmpeg = find_ffmpeg()
    output_files = []

    for r in rallies:
        start = max(0, r["start_sec"] - padding_sec)
        end = r["end_sec"] + padding_sec
        duration = end - start
        out_path = os.path.join(output_dir, f"rally_{r['id']:03d}{name_suffix}.mp4")

        run_ffmpeg([
            ffmpeg, "-y", "-i", video_path, "-ss", str(start),
            "-t", str(duration), *h264_encode_args(23), "-movflags", "+faststart", out_path,
        ], out_path)
        if enhance_annotated or enhance_review:
            enhanced_path = os.path.join(output_dir, f"_enhanced_{r['id']:03d}.mp4")
            renderer = enhance_review_clip if enhance_review else enhance_annotated_clip
            renderer(out_path, enhanced_path, records or {}, fps, int(round(start * fps)),
                     int(r['id']), int(r['start_frame']), int(r['end_frame']))
            os.replace(enhanced_path, out_path)
            mux_original_audio(out_path, audio_source, start, duration, out_path)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            output_files.append(out_path)
            print(f"  Rally {r['id']:3d}: {start:.1f}s - {end:.1f}s → {out_path}")

    return output_files


def clip_highlights(video_path, rallies, output_dir, fps, padding_sec=2.0,
                    records=None, enhance_annotated=False, enhance_review=False,
                    audio_source=None, name_suffix=''):
    """将所有回合拼接为一个集锦视频"""
    os.makedirs(output_dir, exist_ok=True)
    ffmpeg = find_ffmpeg()

    # Step 1: 切出每个回合
    clips = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(rallies):
            start = max(0, r["start_sec"] - padding_sec)
            end = r["end_sec"] + padding_sec
            clip_path = os.path.join(tmp, f"clip_{i:04d}.mp4")
            run_ffmpeg([
                ffmpeg, "-y", "-i", video_path, "-ss", str(start),
                "-t", str(end - start), *h264_encode_args(23), clip_path,
            ], clip_path)
            if enhance_annotated or enhance_review:
                enhanced_path = os.path.join(tmp, f"enhanced_{i:04d}.mp4")
                renderer = enhance_review_clip if enhance_review else enhance_annotated_clip
                renderer(clip_path, enhanced_path, records or {}, fps, int(round(start * fps)),
                         int(r['id']), int(r['start_frame']), int(r['end_frame']))
                os.replace(enhanced_path, clip_path)
                mux_original_audio(clip_path, audio_source, start, end - start, clip_path)
            if os.path.exists(clip_path):
                clips.append(clip_path)

        if not clips:
            print("没有找到回合片段")
            return []

        # Step 2: 用 concat demuxer 拼接
        concat_list = os.path.join(tmp, "concat.txt")
        with open(concat_list, "w") as f:
            for clip in clips:
                f.write(f"file '{clip}'\n")

        output_path = os.path.join(output_dir, f"highlights{name_suffix}.mp4")
        run_ffmpeg([
            ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", concat_list,
            *h264_encode_args(23), "-movflags", "+faststart", output_path,
        ], output_path)

        if os.path.exists(output_path):
            print(f"集锦视频: {output_path} ({len(clips)} 个回合, {sum(r['end_sec']-r['start_sec']+padding_sec*2 for r in rallies):.0f}秒)")
            return [output_path]

    return []


def clip_timeline(video_path, rallies, output_dir, fps):
    """输出回合时间线 JSON"""
    os.makedirs(output_dir, exist_ok=True)
    timeline = {
        "video": video_path,
        "fps": fps,
        "total_rallies": len(rallies),
        "rallies": rallies,
    }
    out_path = os.path.join(output_dir, "rally_timeline.json")
    with open(out_path, "w") as f:
        json.dump(timeline, f, ensure_ascii=False, indent=2)
    print(f"时间线: {out_path}")
    return [out_path]


def main():
    import argparse
    p = argparse.ArgumentParser(description="回合视频剪辑")
    p.add_argument("--video-path", required=True, help="原始视频路径")
    p.add_argument("--rally-file", required=True, help="rally_segments.json 路径")
    p.add_argument("--output-dir", required=True, help="输出目录")
    p.add_argument("--mode", default="highlights", choices=["clips", "highlights", "timeline"])
    p.add_argument("--padding", type=float, default=1.5, help="回合前后保留秒数")
    p.add_argument("--detections", help="逐帧 detections.jsonl，用于增强 AI 标注剪辑")
    p.add_argument("--enhance-annotated", action="store_true", help="添加优化战术面板、短轨迹和小球场")
    p.add_argument("--enhance-review", action="store_true", help="生成 9:16 竖屏战术复盘")
    p.add_argument("--audio-source", help="按原时间轴恢复现场音频的原始视频")
    p.add_argument("--name-suffix", default="", help="非覆盖模式的安全文件名后缀")
    args = p.parse_args()

    with open(args.rally_file, encoding="utf-8-sig") as f:
        data = json.load(f)

    rallies = data["rallies"]
    fps = data["fps"]
    if args.name_suffix and not __import__('re').fullmatch(r'_[0-9_]+', args.name_suffix):
        raise RuntimeError("无效的输出文件名后缀")
    enhanced = args.enhance_annotated or args.enhance_review
    records = load_detection_records(args.detections) if enhanced else {}
    if enhanced and not records:
        raise RuntimeError("AI 标注剪辑缺少有效的逐帧分析数据")
    print(f"视频: {args.video_path}")
    print(f"模式: {args.mode}, 回合数: {len(rallies)}, 帧率: {fps}")

    if args.mode == "clips":
        clip_clips(args.video_path, rallies, args.output_dir, fps, args.padding, records,
                   args.enhance_annotated, args.enhance_review, args.audio_source, args.name_suffix)
    elif args.mode == "highlights":
        clip_highlights(args.video_path, rallies, args.output_dir, fps, args.padding, records,
                        args.enhance_annotated, args.enhance_review, args.audio_source, args.name_suffix)
    elif args.mode == "timeline":
        clip_timeline(args.video_path, rallies, args.output_dir, fps)


if __name__ == "__main__":
    main()
