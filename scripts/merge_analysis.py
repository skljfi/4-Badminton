"""Merge player and shuttle JSONL stages by original frame number."""

import argparse
import json
from pathlib import Path


def read_records(path):
    records = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[int(record["frame"])] = record
    return records


def merge_records(players_path, shuttle_path, output_path):
    players = read_records(players_path)
    shuttle = read_records(shuttle_path)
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
