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

import json, os, shutil, subprocess, sys, tempfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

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
PAIR_COLORS = ((70, 245, 210), (255, 220, 40))
FONT_PATHS = [
    Path(__file__).with_name('simhei.ttf'),
    Path('C:/Windows/Fonts/msyh.ttc'),
    Path('C:/Windows/Fonts/simhei.ttf'),
    Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
]
CHINESE_FONT = next((path for path in FONT_PATHS if path.exists()), None)
FONT_CACHE = {}


def draw_unicode_batch(frame, items):
    if not items:
        return
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for text, position, size, color in items:
        if CHINESE_FONT:
            font = FONT_CACHE.setdefault(size, ImageFont.truetype(str(CHINESE_FONT), size))
            draw.text(position, text, font=font, fill=(color[2], color[1], color[0]))
        else:
            draw.text(position, text, fill=(color[2], color[1], color[0]))
    frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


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


def moving_ball_windows(records, start_frame, end_frame, fps):
    active_frames = []
    previous = None
    for frame in range(start_frame, end_frame + 1):
        record = records.get(frame)
        ball = (record.get('shuttlecock') or {}).get('image') if record else None
        if not ball:
            continue
        current = (float(ball[0]), float(ball[1]), frame)
        if previous is not None:
            gap = frame - previous[2]
            movement = float(np.hypot(current[0] - previous[0], current[1] - previous[1]))
            if 1 <= gap <= 5 and 2 <= movement <= 180:
                active_frames.append(frame)
        previous = current
    if not active_frames:
        return []
    groups, current_group = [], [active_frames[0]]
    for frame in active_frames[1:]:
        if frame - current_group[-1] <= int(fps * 1.2):
            current_group.append(frame)
        else:
            if len(current_group) >= 2:
                groups.append(current_group)
            current_group = [frame]
    if len(current_group) >= 2:
        groups.append(current_group)
    pad = int(fps * .6)
    return [(max(start_frame, group[0] - pad), min(end_frame, group[-1] + pad)) for group in groups]


def translucent_panel(frame, top_left, bottom_right, alpha=0.72):
    overlay = frame.copy()
    cv2.rectangle(overlay, top_left, bottom_right, (7, 14, 27), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, top_left, bottom_right, (67, 86, 112), 1, cv2.LINE_AA)


def rounded_panel(frame, top_left, bottom_right, radius=16, color=(7, 14, 27),
                  alpha=.82, border=(67, 86, 112)):
    x1, y1 = top_left
    x2, y2 = bottom_right
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for center in ((x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                   (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)):
        cv2.circle(overlay, center, radius, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x1 + radius, y1), (x2 - radius, y2), border, 1, cv2.LINE_AA)


def draw_mini_court(frame, record, x, y, width, height, focus_pair=None):
    translucent_panel(frame, (x, y), (x + width, y + height), 0.78)
    margin = max(8, width // 12)
    available_width, available_height = width - margin * 2, height - margin * 2
    scale = min(available_width / 6.1, available_height / 13.4)
    court_width, court_height = 6.1 * scale, 13.4 * scale
    left = int(x + (width - court_width) / 2)
    right = int(left + court_width)
    top = int(y + (height - court_height) / 2)
    bottom = int(top + court_height)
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
    singles = int((right - left) * .46 / 6.1)
    cv2.line(frame, (left + singles, top), (left + singles, bottom), line, 1, cv2.LINE_AA)
    cv2.line(frame, (right - singles, top), (right - singles, bottom), line, 1, cv2.LINE_AA)
    back_service = int((bottom - top) * .76 / 13.4)
    cv2.line(frame, (left, top + back_service), (right, top + back_service), line, 1, cv2.LINE_AA)
    cv2.line(frame, (left, bottom - back_service), (right, bottom - back_service), line, 1, cv2.LINE_AA)

    players = record.get('players', {})
    selected_slots = list(focus_pair or [])
    for index, slot in enumerate(SLOTS):
        point = (players.get(slot) or {}).get('court')
        if not point or len(point) < 2:
            continue
        px = int(left + np.clip(float(point[0]) / 6.1, 0, 1) * (right - left))
        py = int(top + np.clip(float(point[1]) / 13.4, 0, 1) * (bottom - top))
        selected = not selected_slots or slot in selected_slots
        color = (PAIR_COLORS[selected_slots.index(slot)] if slot in selected_slots else
                 (SLOT_COLORS[slot] if selected else tuple(int(value * .35) for value in SLOT_COLORS[slot])))
        cv2.circle(frame, (px, py), max(4, width // (28 if selected else 36)), color, -1, cv2.LINE_AA)
        label = ('A' if selected_slots.index(slot) == 0 else 'B') if slot in selected_slots else f'P{index + 1}'
        cv2.putText(frame, label, (px + 5, py - 5), cv2.FONT_HERSHEY_SIMPLEX,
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


def draw_enhanced_overlay(frame, record, rally_id, histories, distances, grids, focus_pair):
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
    draw_focus_markers(frame, record, focus_pair)

    focus_pair = tuple(focus_pair or ('N0', 'N1'))
    panel_w, panel_h = int(310 * max(.72, scale)), int(175 * max(.72, scale))
    panel_x = int(18 * max(.72, scale))
    # Keep broadcast scoreboards and channel logos unobstructed.
    panel_y = max(int(height * .18), int(118 * max(.72, scale)))
    rounded_panel(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h),
                  radius=max(8, int(13 * max(.72, scale))), alpha=.82)
    stance = team_stance(record, focus_pair[0], focus_pair[1])
    stance_cn = {'FRONT / BACK': '前后站', 'SIDE / SIDE': '左右站'}.get(stance, '数据不足')
    text_scale = max(.72, scale)
    text_items = [
        (f'第 {rally_id} 回合 · {stance_cn}', (panel_x + 14, panel_y + 10),
         max(15, int(21 * text_scale)), (255, 255, 255)),
        (f'同队 焦点{SLOTS.index(focus_pair[0])+1} + 焦点{SLOTS.index(focus_pair[1])+1}',
         (panel_x + 14, panel_y + 43), max(12, int(16 * text_scale)), SLOT_COLORS[focus_pair[0]]),
    ]
    for index, slot in enumerate(focus_pair):
        x = panel_x + 14 + index * panel_w // 2
        text_items.extend([
            (f'{"A" if index == 0 else "B"}  {distances[slot]:.1f} 米',
             (x, panel_y + 78), max(13, int(17 * text_scale)), SLOT_COLORS[slot]),
            (f'覆盖 {len(grids[slot]) * .25:.1f} ㎡',
             (x, panel_y + 108), max(11, int(14 * text_scale)), (215, 225, 235)),
        ])
    draw_unicode_batch(frame, text_items)

    court_w, court_h = int(180 * max(.72, scale)), int(300 * max(.72, scale))
    draw_mini_court(frame, record, width - court_w - int(18 * max(.72, scale)),
                    panel_y, court_w, court_h, focus_pair)


def enhance_annotated_clip(input_path, output_path, records, fps, absolute_start_frame,
                           rally_id, rally_start_frame, rally_end_frame, focus_pair=None):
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
        active_windows = moving_ball_windows(records, rally_start_frame, rally_end_frame, actual_fps)
        active_index = 0
        focus_pair = tuple(focus_pair or ('N0', 'N1'))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            absolute_frame = absolute_start_frame + local_frame
            record = records.get(absolute_frame)
            while active_index < len(active_windows) and absolute_frame > active_windows[active_index][1]:
                active_index += 1
            play_active = (active_index < len(active_windows)
                           and active_windows[active_index][0] <= absolute_frame <= active_windows[active_index][1])
            if play_active and rally_start_frame <= absolute_frame <= rally_end_frame and record is not None:
                update_rally_metrics(record, previous, distances, grids)
                last_record = record
                last_record_frame = absolute_frame
            # Bridge only very short detector gaps inside the rally. Never
            # leave tactical graphics over replays, celebrations or close-ups.
            show_overlay = (play_active and rally_start_frame <= absolute_frame <= rally_end_frame
                            and last_record is not None
                            and absolute_frame - last_record_frame <= 5)
            if show_overlay:
                draw_enhanced_overlay(frame, last_record, rally_id, histories, distances, grids, focus_pair)
            writer.write(frame)
            local_frame += 1
        cap.release()
        writer.release()
        run_ffmpeg([find_ffmpeg(), '-y', '-i', temp_avi, *h264_encode_args(22),
                    '-movflags', '+faststart', str(output_path)], output_path)


def draw_short_trajectories(frame, record, histories, focus_pair=None):
    players = record.get('players', {})
    for slot in SLOTS:
        point = (players.get(slot) or {}).get('image')
        if point and len(point) >= 2:
            histories[slot].append((int(point[0]), int(point[1])))
        history = list(histories[slot])
        for index, position in enumerate(history):
            alpha = (index + 1) / max(1, len(history))
            base_color = PAIR_COLORS[list(focus_pair).index(slot)] if focus_pair and slot in focus_pair else SLOT_COLORS[slot]
            color = tuple(int(value * (.3 + .7 * alpha)) for value in base_color)
            cv2.circle(frame, position, max(2, int(2 + alpha * 3)), color, -1, cv2.LINE_AA)


def draw_focus_markers(frame, record, focus_pair):
    players = record.get('players', {})
    for index, slot in enumerate(focus_pair):
        point = (players.get(slot) or {}).get('image')
        if not point:
            continue
        x, y = int(point[0]), int(point[1])
        marker_y = max(28, y - max(60, int(frame.shape[0] * .11)))
        color = PAIR_COLORS[index]
        cv2.circle(frame, (x, marker_y), 15, (5, 12, 20), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, marker_y), 15, color, 2, cv2.LINE_AA)
        cv2.putText(frame, 'A' if index == 0 else 'B', (x - 6, marker_y + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2, cv2.LINE_AA)


def draw_review_frame(frame, record, rally_id, histories, distances, grids,
                      stance_history, progress, current_speed, max_speed, focus_pair):
    draw_short_trajectories(frame, record, histories, focus_pair)
    draw_focus_markers(frame, record, focus_pair)
    canvas = np.zeros((1280, 720, 3), dtype=np.uint8)
    canvas[:] = (8, 12, 20)
    for y in range(1280):
        canvas[y, :, 0] = min(30, 8 + y // 90)

    lime = (65, 245, 205)
    stance = team_stance(record, focus_pair[0], focus_pair[1])
    badge_color = (180, 95, 245) if stance == 'FRONT / BACK' else (40, 175, 245)
    cv2.rectangle(canvas, (18, 18), (24, 102), lime, -1, cv2.LINE_AA)
    rounded_panel(canvas, (526, 62), (700, 110), radius=12, color=(12, 18, 29), alpha=.92,
                  border=badge_color)

    video = cv2.resize(frame, (720, 405), interpolation=cv2.INTER_AREA)
    canvas[125:530, :] = video
    cv2.line(canvas, (0, 530), (720, 530), lime, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 125), (719, 529), (65, 85, 108), 1, cv2.LINE_AA)

    draw_mini_court(canvas, record, 18, 565, 168, 300, focus_pair)
    rounded_panel(canvas, (202, 565), (702, 865), radius=14, color=(11, 17, 27), alpha=.9)
    rounded_panel(canvas, (218, 674), (442, 785), radius=12, color=(14, 22, 35), alpha=.92,
                  border=SLOT_COLORS[focus_pair[0]])
    rounded_panel(canvas, (454, 674), (686, 785), radius=12, color=(14, 22, 35), alpha=.92,
                  border=SLOT_COLORS[focus_pair[1]])
    text_items = []
    stance_cn = {'FRONT / BACK': '前后站', 'SIDE / SIDE': '左右站'}.get(stance, '数据不足')
    text_items.extend([
        ('羽毛球 AI 赛后复盘', (28, 18), 34, lime),
        (f'第 {rally_id} 回合 · 战术复盘', (29, 72), 20, (220, 230, 240)),
        (stance_cn, (552, 74), 18, (255, 255, 255)),
        ('战术数据', (222, 578), 24, (255, 255, 255)),
        (f'同队：焦点 {SLOTS.index(focus_pair[0])+1} + 焦点 {SLOTS.index(focus_pair[1])+1}',
         (222, 620), 18, SLOT_COLORS[focus_pair[0]]),
    ])
    for index, slot in enumerate(focus_pair):
        x = 222 + index * 236
        y = 720
        text_items.extend([
            (f'{"A" if index==0 else "B"}  跑动 {distances[slot]:.1f} 米', (x, y - 20), 18, SLOT_COLORS[slot]),
            (f'覆盖 {len(grids[slot]) * .25:.1f} 平方米', (x, y + 15), 16, (205, 218, 232)),
        ])
    speed_text = f'{current_speed:.0f} km/h' if current_speed >= 40 else '数据不足'
    max_text = f'{max_speed:.0f} km/h' if max_speed >= 40 else '--'
    text_items.append((f'当前球速 {speed_text}    最高 {max_text}', (222, 814), 17, lime))
    front_count = sum(state == 'FRONT / BACK' for state in stance_history)
    side_count = sum(state == 'SIDE / SIDE' for state in stance_history)
    stance_total = front_count + side_count
    front_pct = int(round(front_count / stance_total * 100)) if stance_total else 0
    side_pct = 100 - front_pct if stance_total else 0
    bar_x, bar_y, bar_w = 222, 848, 460
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + 8), (35, 47, 64), -1)
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + int(bar_w * front_pct / 100), bar_y + 8),
                  (180, 95, 245), -1)
    text_items.append((f'前后站 {front_pct}%    左右站 {side_pct}%', (222, 832), 14, (190, 204, 220)))

    text_items.append(('站位时间轴', (22, 890), 20, (220, 230, 240)))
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
    rounded_panel(canvas, (22, 1034), (698, 1122), radius=14, color=(10, 17, 27), alpha=.88)
    total_distance = distances[focus_pair[0]] + distances[focus_pair[1]]
    dominant = '前后站' if front_pct >= side_pct else '左右站'
    text_items.extend([
        ('紫色：前后站    橙色：左右站', (22, 1000), 15, (175, 190, 208)),
        ('回合摘要', (42, 1048), 19, lime),
        (f'主要站位：{dominant}    两人总跑动：{total_distance:.1f} 米', (42, 1082), 17, (220, 230, 240)),
        (f'进度 {int(progress * 100)}%', (600, 1000), 14, (175, 190, 208)),
        ('本地 AI 视觉估算 · 仅供训练复盘参考', (160, 1152), 17, (120, 142, 168)),
        ('4-BADMINTON', (248, 1206), 28, lime),
    ])
    draw_unicode_batch(canvas, text_items)
    return canvas


def draw_review_idle_frame(frame, rally_id, focus_pair, status_text):
    canvas = np.zeros((1280, 720, 3), dtype=np.uint8)
    canvas[:] = (8, 12, 20)
    for y in range(1280):
        canvas[y, :, 0] = min(30, 8 + y // 90)
    lime = (65, 245, 205)
    cv2.rectangle(canvas, (18, 18), (24, 102), lime, -1, cv2.LINE_AA)
    rounded_panel(canvas, (526, 62), (700, 110), radius=12, color=(12, 18, 29),
                  alpha=.92, border=(95, 112, 138))
    video = cv2.resize(frame, (720, 405), interpolation=cv2.INTER_AREA)
    canvas[125:530, :] = video
    cv2.line(canvas, (0, 530), (720, 530), lime, 2, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 125), (719, 529), (65, 85, 108), 1, cv2.LINE_AA)
    draw_mini_court(canvas, {'players': {}}, 18, 565, 168, 300, focus_pair)
    rounded_panel(canvas, (202, 565), (702, 865), radius=14, color=(11, 17, 27), alpha=.9)
    rounded_panel(canvas, (218, 674), (442, 785), radius=12, color=(14, 22, 35), alpha=.92)
    rounded_panel(canvas, (454, 674), (686, 785), radius=12, color=(14, 22, 35), alpha=.92)
    x0, y0, bar_w, bar_h = 22, 938, 676, 44
    cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, y0 + bar_h), (31, 42, 59), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + bar_w, y0 + bar_h), (95, 112, 138), 1)
    rounded_panel(canvas, (22, 1034), (698, 1122), radius=14, color=(10, 17, 27), alpha=.88)
    first, second = (SLOTS.index(focus_pair[0]) + 1, SLOTS.index(focus_pair[1]) + 1)
    draw_unicode_batch(canvas, [
        ('羽毛球 AI 赛后复盘', (28, 18), 34, lime),
        (f'第 {rally_id} 回合 · 战术复盘', (29, 72), 20, (220, 230, 240)),
        (status_text, (548, 74), 18, (175, 190, 208)),
        ('战术数据', (222, 578), 24, (255, 255, 255)),
        (f'同队：焦点 {first} + 焦点 {second}', (222, 620), 18, SLOT_COLORS[focus_pair[0]]),
        ('A  跑动 --', (238, 700), 18, (175, 190, 208)),
        ('覆盖 --', (238, 738), 16, (140, 158, 180)),
        ('B  跑动 --', (474, 700), 18, (175, 190, 208)),
        ('覆盖 --', (474, 738), 16, (140, 158, 180)),
        ('当前球速 --    最高 --', (222, 814), 17, (140, 158, 180)),
        ('站位时间轴', (22, 890), 20, (220, 230, 240)),
        ('等待有效比赛数据', (42, 1070), 19, (175, 190, 208)),
        ('本地 AI 视觉估算 · 仅供训练复盘参考', (160, 1152), 17, (120, 142, 168)),
        ('4-BADMINTON', (248, 1206), 28, lime),
    ])
    return canvas


def enhance_review_clip(input_path, output_path, records, fps, absolute_start_frame,
                        rally_id, rally_start_frame, rally_end_frame, focus_pair=None):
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
        active_windows = moving_ball_windows(records, rally_start_frame, rally_end_frame, actual_fps)
        active_index = 0
        focus_pair = tuple(focus_pair or ('N0', 'N1'))
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            absolute_frame = absolute_start_frame + local_frame
            record = records.get(absolute_frame)
            pair_ready = bool(record and all((record.get('players', {}).get(slot) or {}).get('court')
                                             for slot in focus_pair))
            while active_index < len(active_windows) and absolute_frame > active_windows[active_index][1]:
                active_index += 1
            ball_active = (active_index < len(active_windows)
                           and active_windows[active_index][0] <= absolute_frame <= active_windows[active_index][1])
            play_active = ball_active or pair_ready
            if play_active and pair_ready and rally_start_frame <= absolute_frame <= rally_end_frame:
                update_rally_metrics(record, previous, distances, grids)
                last_record, last_record_frame = record, absolute_frame
            show = (play_active and pair_ready and last_record is not None
                    and absolute_frame - last_record_frame <= 5)
            if show:
                stance = team_stance(last_record, focus_pair[0], focus_pair[1])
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
                                           stance_history, progress, speed, max_speed, focus_pair)
            else:
                status = '同队数据不足' if play_active else '非比赛画面'
                canvas = draw_review_idle_frame(frame, rally_id, focus_pair, status)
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
               audio_source=None, name_suffix='', focus_pair=None):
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
                     int(r['id']), int(r['start_frame']), int(r['end_frame']), focus_pair)
            os.replace(enhanced_path, out_path)
            mux_original_audio(out_path, audio_source, start, duration, out_path)

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            output_files.append(out_path)
            print(f"  Rally {r['id']:3d}: {start:.1f}s - {end:.1f}s → {out_path}")

    return output_files


def clip_highlights(video_path, rallies, output_dir, fps, padding_sec=2.0,
                    records=None, enhance_annotated=False, enhance_review=False,
                    audio_source=None, name_suffix='', focus_pair=None,
                    segment_cache_dir=None):
    """将所有回合拼接为一个集锦视频"""
    os.makedirs(output_dir, exist_ok=True)
    ffmpeg = find_ffmpeg()

    # Step 1: 切出每个回合
    clips = []
    cache_dir = Path(segment_cache_dir) if segment_cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, r in enumerate(rallies):
            start = max(0, r["start_sec"] - padding_sec)
            end = r["end_sec"] + padding_sec
            clip_path = os.path.join(tmp, f"clip_{i:04d}.mp4")
            cached = cache_dir / f"rally_{int(r['id']):03d}_{int(r['start_frame'])}_{int(r['end_frame'])}.mp4" if cache_dir else None
            if cached and cached.exists() and cached.stat().st_size > 0:
                shutil.copy2(cached, clip_path)
            else:
                target = str(cached) if cached else clip_path
                run_ffmpeg([
                    ffmpeg, "-y", "-i", video_path, "-ss", str(start),
                    "-t", str(end - start), *h264_encode_args(23), target,
                ], target)
                if cached:
                    shutil.copy2(cached, clip_path)
            if enhance_annotated or enhance_review:
                enhanced_path = os.path.join(tmp, f"enhanced_{i:04d}.mp4")
                renderer = enhance_review_clip if enhance_review else enhance_annotated_clip
                renderer(clip_path, enhanced_path, records or {}, fps, int(round(start * fps)),
                         int(r['id']), int(r['start_frame']), int(r['end_frame']), focus_pair)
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
    p.add_argument("--focus-pair", default="N0,N1",
                   choices=["N0,N1", "N0,F0", "N0,F1", "N1,F0", "N1,F1", "F0,F1"],
                   help="同队复盘焦点")
    p.add_argument("--min-pair-coverage", type=float, default=0.0, help="竖屏复盘每回合同队共同可见率阈值")
    p.add_argument("--segment-cache-dir", help="可复用的回合基础切片缓存目录")
    args = p.parse_args()

    with open(args.rally_file, encoding="utf-8-sig") as f:
        data = json.load(f)

    rallies = data["rallies"]
    fps = data["fps"]
    if args.name_suffix and not __import__('re').fullmatch(r'_[0-9_]+', args.name_suffix):
        raise RuntimeError("无效的输出文件名后缀")
    enhanced = args.enhance_annotated or args.enhance_review
    focus_pair = tuple(args.focus_pair.split(','))
    records = load_detection_records(args.detections) if enhanced else {}
    if enhanced and not records:
        raise RuntimeError("AI 标注剪辑缺少有效的逐帧分析数据")
    if args.enhance_review and args.min_pair_coverage > 0:
        filtered = []
        for rally in rallies:
            start, end = int(rally['start_frame']), int(rally['end_frame'])
            both = 0
            for frame in range(start, end + 1):
                record = records.get(frame)
                players = record.get('players', {}) if record else {}
                both += int(all((players.get(slot) or {}).get('court') for slot in focus_pair))
            coverage = both / max(1, end - start + 1)
            if coverage >= args.min_pair_coverage:
                filtered.append(rally)
            else:
                print(f"  Skip rally {rally['id']}: pair coverage {coverage:.1%}")
        rallies = filtered
        if not rallies:
            raise RuntimeError("没有达到同队共同可见率要求的回合")
    print(f"视频: {args.video_path}")
    print(f"模式: {args.mode}, 回合数: {len(rallies)}, 帧率: {fps}")

    if args.mode == "clips":
        clip_clips(args.video_path, rallies, args.output_dir, fps, args.padding, records,
                   args.enhance_annotated, args.enhance_review, args.audio_source,
                   args.name_suffix, focus_pair)
    elif args.mode == "highlights":
        clip_highlights(args.video_path, rallies, args.output_dir, fps, args.padding, records,
                        args.enhance_annotated, args.enhance_review, args.audio_source,
                        args.name_suffix, focus_pair, args.segment_cache_dir)
    elif args.mode == "timeline":
        clip_timeline(args.video_path, rallies, args.output_dir, fps)


if __name__ == "__main__":
    main()
