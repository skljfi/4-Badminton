"""Merge player and shuttle JSONL stages by original frame number."""

import argparse
import json
import math
from pathlib import Path


def read_records(path):
    records = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[int(record["frame"])] = record
    return records


def interpolate_short_player_gaps(records):
    if not records:
        return 0
    sample = next(iter(records.values()))
    frame = int(sample.get('frame', 1))
    time_sec = float(sample.get('time_sec') or 0)
    fps = frame / time_sec if time_sec > 0 else 30.0
    max_gap = max(3, int(round(fps * .35)))
    filled = 0
    frames_present = set(records)
    for slot in ('N0', 'N1', 'F0', 'F1'):
        valid = []
        for frame_number in sorted(records):
            player = (records[frame_number].get('players', {}).get(slot) or {})
            if player.get('court') and player.get('image') and not player.get('predicted'):
                valid.append((frame_number, player))
        for (first_frame, first), (second_frame, second) in zip(valid, valid[1:]):
            gap = second_frame - first_frame
            if gap <= 1 or gap - 1 > max_gap:
                continue
            if not all(frame_number in frames_present for frame_number in range(first_frame + 1, second_frame)):
                continue
            court_distance = math.hypot(second['court'][0] - first['court'][0],
                                        second['court'][1] - first['court'][1])
            if court_distance > max(1.5, gap / fps * 8.0):
                continue
            for frame_number in range(first_frame + 1, second_frame):
                player = records[frame_number]['players'][slot]
                if player.get('court'):
                    continue
                ratio = (frame_number - first_frame) / gap
                player['image'] = [first['image'][axis] * (1 - ratio) + second['image'][axis] * ratio
                                   for axis in range(2)]
                player['court'] = [first['court'][axis] * (1 - ratio) + second['court'][axis] * ratio
                                   for axis in range(2)]
                player['speed'] = first.get('speed')
                player['predicted'] = True
                alias = 'upper' if slot == 'N0' else ('lower' if slot == 'F0' else None)
                if alias:
                    records[frame_number]['players'][alias] = dict(player)
                filled += 1
    return filled


def merge_records(players_path, shuttle_path, output_path):
    players = read_records(players_path)
    shuttle = read_records(shuttle_path)
    interpolated_players = interpolate_short_player_gaps(players)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    matched_shuttle = 0
    with output.open("w", encoding="utf-8") as handle:
        for frame in sorted(players):
            record = players[frame]
            shuttle_record = shuttle.get(frame)
            if shuttle_record is not None:
                record["shuttlecock"] = shuttle_record.get("shuttlecock", {"image": None})
                if record["shuttlecock"].get("image"):
                    matched_shuttle += 1
            record["schema_version"] = "1.1-hybrid"
            record["analysis_sources"] = {"players": "proxy", "shuttlecock": "original"}
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    result = {
        "player_frames": len(players),
        "shuttle_frames": len(shuttle),
        "merged_frames": len(players),
        "shuttle_detections": matched_shuttle,
        "interpolated_players": interpolated_players,
        "output": str(output),
    }
    print(json.dumps(result, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--players", required=True)
    parser.add_argument("--shuttle", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    merge_records(args.players, args.shuttle, args.output)


if __name__ == "__main__":
    main()
