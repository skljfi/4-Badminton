"""Helpers for four-player scatter plots from schema 1.1 JSONL data."""

import json
import math


SLOTS = ("N0", "N1", "F0", "F1")


def load_slot_points(path, frame_min=None, frame_max=None, court_width=6.1, court_length=13.4):
    points = {slot: [] for slot in SLOTS}
    previous = {slot: None for slot in SLOTS}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            frame = record.get("frame")
            if frame is None or (frame_min is not None and frame < frame_min) or (frame_max is not None and frame > frame_max):
                continue
            players = record.get("players", {})
            for slot in SLOTS:
                court = (players.get(slot) or {}).get("court")
                if not court or len(court) < 2:
                    continue
                x, y = float(court[0]), float(court[1])
                if 0 <= x <= court_width and 0 <= y <= court_length:
                    prior = previous[slot]
                    if prior is not None:
                        gap = int(frame) - prior[0]
                        moved = math.hypot(x - prior[1], y - prior[2])
                        # Reject short-lived identity switches and pose jumps.
                        # A long detection gap starts a new track segment.
                        if 0 < gap <= 30 and moved / gap > .20:
                            continue
                        if 0 < gap <= 3:
                            x = prior[1] * .65 + x * .35
                            y = prior[2] * .65 + y * .35
                    item = (int(frame), x, y)
                    points[slot].append(item)
                    previous[slot] = item
    return points


def movement_summary(points, fps=30, max_speed=8.0, min_movement=0.05):
    distance = 0.0
    speeds = []
    for first, second in zip(points, points[1:]):
        frame_gap = second[0] - first[0]
        if frame_gap <= 0:
            continue
        moved = math.hypot(second[1] - first[1], second[2] - first[2])
        elapsed = frame_gap / fps
        speed = moved / elapsed if elapsed else 0
        if moved >= min_movement and speed <= max_speed:
            distance += moved
            speeds.append(speed)
    return {
        "distance": distance,
        "avg_speed": sum(speeds) / len(speeds) if speeds else 0.0,
        "max_speed": max(speeds) if speeds else 0.0,
        "samples": len(points),
    }
