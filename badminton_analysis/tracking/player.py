from collections import deque
from itertools import permutations

import numpy as np

from ..court.mapper import CourtMapper


class PlayerTracker:
    """Track one or two players per court half and infer singles/doubles."""

    SLOT_NAMES = ("N0", "N1", "F0", "F1")
    REGION_SLOTS = {"upper": ("N0", "N1"), "lower": ("F0", "F1")}
    SLOT_COLORS = {
        "N0": (0, 255, 255),
        "N1": (0, 190, 255),
        "F0": (255, 0, 255),
        "F1": (210, 80, 255),
    }

    def __init__(self, corners, threshold=680, history_size=50, detection_writer=None, fps=30,
                 output_mapping=None):
        self.threshold = threshold
        self.fps = fps
        self.detection_writer = detection_writer
        self.max_frame_distance = 8.0 / self.fps
        self.court_mapper = CourtMapper(corners)

        self.players = {slot: None for slot in self.SLOT_NAMES}
        self.last_positions = {slot: None for slot in self.SLOT_NAMES}
        self.history = {slot: deque(maxlen=history_size) for slot in self.SLOT_NAMES}
        self.court_history = {slot: deque(maxlen=history_size) for slot in self.SLOT_NAMES}
        self.match_stats = {slot: self._empty_stats() for slot in self.SLOT_NAMES}
        self.rally_stats = {slot: self._empty_stats() for slot in self.SLOT_NAMES}
        self.current_speed = {slot: 0 for slot in self.SLOT_NAMES}
        self.appearance = {slot: None for slot in self.SLOT_NAMES}
        self.track_id_to_slot = {}
        self.slot_track_id = {slot: None for slot in self.SLOT_NAMES}
        self.missing_frames = {slot: 0 for slot in self.SLOT_NAMES}
        self.last_emitted_positions = {slot: None for slot in self.SLOT_NAMES}
        self.track_motion = {}
        mapping = output_mapping if isinstance(output_mapping, dict) else {}
        self.output_mapping = ({target: source for target, source in mapping.items()
                                if target in self.SLOT_NAMES and source in self.SLOT_NAMES}
                               if len(mapping) == 4 else {slot: slot for slot in self.SLOT_NAMES})
        self.source_to_output = {source: target for target, source in self.output_mapping.items()}

        # A high percentile tolerates occasional missed detections. We only
        # upgrade to doubles after both halves repeatedly contain two players.
        self.count_observations = deque(maxlen=45)
        self.game_type = "unknown"
        self.detected_player_count = 0
        self.player_count_confidence = 0.0
        self.solo_region = None

    @staticmethod
    def _empty_stats():
        return {"total_distance": 0, "max_speed": 0, "total_frames": 0}

    @staticmethod
    def _empty_player_record():
        return {
            "image": None,
            "court": None,
            "speed": None,
            "predicted": False,
            "hands": {"left": None, "right": None},
        }

    def _initialize_player_record(self):
        return {slot: self._empty_player_record() for slot in self.SLOT_NAMES}

    @staticmethod
    def _point_or_none(point, zero_is_none=False):
        if point is None:
            return None
        try:
            x, y = point[0], point[1]
        except (TypeError, IndexError):
            return None
        if x is None or y is None:
            return None
        if zero_is_none and float(x) == 0.0 and float(y) == 0.0:
            return None
        return [float(x), float(y)]

    def _observe_player_count(self, upper_count, lower_count):
        self.count_observations.append((min(2, upper_count), min(2, lower_count)))
        observations = list(self.count_observations)
        if not observations:
            return

        valid_frames = sum(1 for upper, lower in observations if upper + lower >= 1)
        singles_frames = sum(1 for upper, lower in observations if upper >= 1 and lower >= 1)
        doubles_frames = sum(1 for upper, lower in observations if upper >= 2 and lower >= 2)
        solo_frames = sum(1 for upper, lower in observations if upper + lower == 1)
        doubles_confidence = doubles_frames / max(1, valid_frames)
        singles_confidence = singles_frames / max(1, valid_frames)
        solo_confidence = solo_frames / max(1, valid_frames)

        if valid_frames >= 8 and doubles_confidence >= 0.30:
            self.game_type = "doubles"
            self.detected_player_count = 4
            self.player_count_confidence = doubles_confidence
        elif self.game_type != "doubles" and valid_frames >= 5 and singles_confidence >= 0.45:
            self.game_type = "singles"
            self.detected_player_count = 2
            self.player_count_confidence = singles_confidence
        elif self.game_type not in ("doubles", "singles") and valid_frames >= 5 and solo_confidence >= 0.60:
            self.game_type = "solo"
            self.detected_player_count = 1
            self.player_count_confidence = solo_confidence
            upper_votes = sum(upper for upper, _lower in observations)
            lower_votes = sum(lower for _upper, lower in observations)
            self.solo_region = "upper" if upper_votes >= lower_votes else "lower"
        elif self.detected_player_count == 0:
            # During warm-up report the best current observation.
            self.detected_player_count = min(4, max(upper_count + lower_count, 0))

    def get_match_format(self):
        return {
            "type": self.game_type,
            "player_count": int(self.detected_player_count),
            "confidence": round(float(self.player_count_confidence), 3),
            "samples": len(self.count_observations),
        }

    def get_focus_slots(self):
        if self.game_type == "doubles":
            return list(self.SLOT_NAMES)
        if self.game_type == "singles":
            return ["N0", "F0"]
        if self.game_type == "solo":
            return [self.REGION_SLOTS[self.solo_region][0]] if self.solo_region else []
        return [slot for slot in self.SLOT_NAMES if self.players.get(slot) is not None]

    def get_focus_label(self, slot):
        # Labels must never change when match-format confidence changes. In the
        # old behavior F0 could be P2 during warm-up, then become P3 after the
        # tracker upgraded the match to doubles.
        if slot in self.SLOT_NAMES:
            output_slot = self.source_to_output.get(slot, slot)
            return f"P{self.SLOT_NAMES.index(output_slot) + 1}"
        return slot

    def _active_slots(self, region):
        slots = self.REGION_SLOTS[region]
        if self.game_type == "solo":
            return slots[:1] if region == self.solo_region else ()
        return slots if self.game_type == "doubles" else slots[:1]

    @staticmethod
    def _distance(a, b):
        return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))

    def _tracking_distance(self, point, reference):
        point_court = self.court_mapper.image_to_court(np.asarray(point, dtype=float).tolist())
        reference_court = self.court_mapper.image_to_court(np.asarray(reference, dtype=float).tolist())
        if len(point_court) >= 2 and len(reference_court) >= 2:
            return self._distance(point_court, reference_court)
        return self._distance(point, reference)

    def _predicted_position(self, slot):
        history = list(self.history[slot])
        if len(history) >= 2:
            previous, current = np.asarray(history[-2]), np.asarray(history[-1])
            # Do not amplify an already implausible association into another
            # frame. Normal badminton movement between adjacent video frames
            # is far below 0.45 court meters.
            if self._tracking_distance(current, previous) > .30:
                return tuple(current.tolist())
            predicted = current + (current - previous)
            return tuple(predicted.tolist())
        return self.last_positions[slot]

    def _appearance_distance(self, slot, point, appearance_features):
        current = appearance_features.get(point[1]) if appearance_features else None
        reference = self.appearance.get(slot)
        if current is None or reference is None:
            return 0.0
        current, reference = np.asarray(current, dtype=float), np.asarray(reference, dtype=float)
        if current.size > 3 and reference.size == current.size:
            denominator = float(np.linalg.norm(current) * np.linalg.norm(reference))
            return 1.0 - float(np.dot(current, reference) / denominator) if denominator else 0.0
        hue = min(abs(current[0] - reference[0]), 180 - abs(current[0] - reference[0])) / 90.0
        saturation = abs(current[1] - reference[1]) / 255.0
        value = abs(current[2] - reference[2]) / 255.0
        return float(hue * 1.5 + saturation + value * .35)

    def _assignment_cost(self, slot, point, appearance_features):
        previous = self._predicted_position(slot)
        position_cost = self._tracking_distance(point, previous) if previous is not None else 0.0
        return position_cost + self._appearance_distance(slot, point, appearance_features) * 3.0

    def _plausible_reassociation(self, slot, point):
        emitted = self.last_emitted_positions.get(slot)
        if emitted is not None:
            return self._tracking_distance(point, emitted) <= .55
        previous = self._predicted_position(slot)
        if previous is None:
            return True
        gap_seconds = self.missing_frames.get(slot, 0) / max(1.0, float(self.fps))
        # Normal frame-to-frame movement must remain local. A temporarily
        # missing player gets a wider gate, capped at two court meters.
        limit = min(2.0, .40 + gap_seconds * 5.0)
        return self._tracking_distance(point, previous) <= limit

    def _assign_region(self, region, candidates, appearance_features=None, excluded_slots=None):
        excluded_slots = set(excluded_slots or ())
        slots = tuple(slot for slot in self._active_slots(region) if slot not in excluded_slots)
        candidates = list(candidates)
        if not candidates or not slots:
            return {}

        # During initialization keep the most court-relevant candidates. Once
        # identities exist, do not discard candidates by image height before
        # comparing Track ID, motion and appearance: that used to select a
        # sideline person while the real overlapping player was still present.
        has_identity_history = any(self.last_positions[slot] is not None for slot in slots)
        if len(candidates) > len(slots) and not has_identity_history:
            reverse = region == "upper"
            candidates = sorted(candidates, key=lambda point: point[1], reverse=reverse)[: len(slots)]
        candidates.sort(key=lambda point: point[0])

        if len(slots) == 1:
            previous = self._predicted_position(slots[0])
            selected = min(candidates, key=lambda point: self._assignment_cost(slots[0], point, appearance_features)) if previous else candidates[0]
            if previous is not None and not self._plausible_reassociation(slots[0], selected):
                return {}
            return {slots[0]: selected}

        if len(candidates) == 1:
            previous_slots = [slot for slot in slots if self.last_positions[slot] is not None]
            if previous_slots:
                slot = min(previous_slots, key=lambda item: self._assignment_cost(item, candidates[0], appearance_features))
            else:
                slot = slots[0]
            if self.last_positions[slot] is not None and not self._plausible_reassociation(slot, candidates[0]):
                return {}
            return {slot: candidates[0]}

        if has_identity_history:
            best = min(
                permutations(candidates, len(slots)),
                key=lambda ordered: sum(
                    self._assignment_cost(slot, point, appearance_features)
                    for slot, point in zip(slots, ordered)
                ),
            )
            matched = {}
            for slot, point in zip(slots, best):
                if self._plausible_reassociation(slot, point):
                    matched[slot] = point
            return matched

        first, second = candidates[:2]
        left_slot, right_slot = slots
        left_previous = self._predicted_position(left_slot)
        right_previous = self._predicted_position(right_slot)
        if left_previous is not None and right_previous is not None:
            direct = (self._assignment_cost(left_slot, first, appearance_features)
                      + self._assignment_cost(right_slot, second, appearance_features))
            crossed = (self._assignment_cost(right_slot, first, appearance_features)
                       + self._assignment_cost(left_slot, second, appearance_features))
            if crossed < direct:
                return {left_slot: second, right_slot: first}
        return {left_slot: first, right_slot: second}

    def write_detection_record(self, frame_index, players_record, ball_image_position, detect_frame_count):
        if self.detection_writer is None:
            return

        # Keep upper/lower aliases so existing heatmap readers remain valid.
        compatible_players = {
            target: players_record.get(source, self._empty_player_record())
            for target, source in self.output_mapping.items()
        }
        compatible_players["upper"] = compatible_players["N0"]
        compatible_players["lower"] = compatible_players["F0"]
        record = {
            "schema_version": "1.1",
            "frame": int(frame_index),
            "time_sec": round(frame_index / self.fps, 6) if self.fps else None,
            "detect_frame": int(detect_frame_count),
            "match_format": self.get_match_format(),
            "players": compatible_players,
            "shuttlecock": {"image": self._point_or_none(ball_image_position, zero_is_none=True)},
        }
        self.detection_writer.write(record)

    def update(self, frame_index, centroids, ball_image_position, left_hand_positions,
               right_hand_positions, detect_frame_count, appearance_features=None,
               track_ids=None):
        players_record = self._initialize_player_record()
        upper, lower = [], []
        for point in centroids:
            track_id = track_ids.get(point[1]) if track_ids else None
            if track_id is not None:
                motion = self.track_motion.setdefault(track_id, deque(maxlen=max(10, int(self.fps * 3))))
                motion.append(tuple(point))
                if len(motion) >= max(10, int(self.fps * 2)):
                    xs = [position[0] for position in motion]
                    ys = [position[1] for position in motion]
                    if float(np.hypot(max(xs) - min(xs), max(ys) - min(ys))) < 18.0:
                        continue
            court_position = self.court_mapper.image_to_court(point)
            if court_position is not None and len(court_position) >= 2:
                raw_region = "upper" if float(court_position[1]) < 6.7 else "lower"
            else:
                raw_region = "upper" if point[1] < self.threshold else "lower"
            # Preserve team side when a tracked player briefly crosses the
            # projected net because of foot-point jitter or partial occlusion.
            tracked = [(slot, self._predicted_position(slot)) for slot in self.SLOT_NAMES
                       if self._predicted_position(slot) is not None]
            if tracked:
                nearest_slot, nearest_point = min(
                    tracked, key=lambda item: self._distance(point, item[1]))
                pixel_distance = self._distance(point, nearest_point)
                nearest_region = "upper" if nearest_slot.startswith('N') else "lower"
                near_net = (court_position is not None and len(court_position) >= 2
                            and abs(float(court_position[1]) - 6.7) <= .45)
                if near_net and pixel_distance <= 220:
                    raw_region = nearest_region
            (upper if raw_region == "upper" else lower).append(point)
        self._observe_player_count(len(upper), len(lower))

        assignments = {}
        remaining = {"upper": list(upper), "lower": list(lower)}
        for region in ("upper", "lower"):
            for point in list(remaining[region]):
                track_id = track_ids.get(point[1]) if track_ids else None
                slot = self.track_id_to_slot.get(track_id)
                if (slot and slot in self._active_slots(region) and slot not in assignments
                        and self._plausible_reassociation(slot, point)):
                    assignments[slot] = point
                    remaining[region].remove(point)
        assignments.update(self._assign_region("upper", remaining["upper"], appearance_features,
                                               excluded_slots=assignments))
        assignments.update(self._assign_region("lower", remaining["lower"], appearance_features,
                                               excluded_slots=assignments))
        self.players = {slot: None for slot in self.SLOT_NAMES}

        for slot, centroid in assignments.items():
            try:
                self.missing_frames[slot] = 0
                left_hand = left_hand_positions.get(centroid[1])
                right_hand = right_hand_positions.get(centroid[1])
                self._update_player_position(slot, centroid, left_hand, right_hand, players_record)
                feature = appearance_features.get(centroid[1]) if appearance_features else None
                if feature is not None:
                    previous_feature = self.appearance.get(slot)
                    self.appearance[slot] = (np.asarray(feature, dtype=float) if previous_feature is None
                                             else np.asarray(previous_feature) * .85 + np.asarray(feature) * .15)
                track_id = track_ids.get(centroid[1]) if track_ids else None
                if track_id is not None:
                    old_track_id = self.slot_track_id.get(slot)
                    if old_track_id is not None and old_track_id != track_id:
                        self.track_id_to_slot.pop(old_track_id, None)
                    previous_slot = self.track_id_to_slot.get(track_id)
                    if previous_slot is None or previous_slot == slot:
                        self.track_id_to_slot[track_id] = slot
                        self.slot_track_id[slot] = track_id
                self.match_stats[slot]["total_frames"] += 1
                self.rally_stats[slot]["total_frames"] += 1
            except Exception as exc:
                print(f"Error processing player position: {exc}")

        prediction_limit = max(3, int(self.fps * .35))
        for slot in self.SLOT_NAMES:
            if slot in assignments:
                continue
            self.missing_frames[slot] += 1
            if self.missing_frames[slot] > prediction_limit or self.last_positions[slot] is None:
                self.last_emitted_positions[slot] = None
                continue
            predicted = self._predicted_position(slot)
            court_position = self.court_mapper.image_to_court(predicted)
            if court_position is None or len(court_position) < 2:
                continue
            court_position = np.asarray(court_position, dtype=float)
            if slot.startswith('N'):
                if not (0 <= court_position[0] <= 6.1 and 0 <= court_position[1] <= 7.15):
                    continue
                court_position[1] = min(court_position[1], 6.69)
            else:
                if not (0 <= court_position[0] <= 6.1 and 6.25 <= court_position[1] <= 13.4):
                    continue
                court_position[1] = max(court_position[1], 6.71)
            self.players[slot] = predicted
            self.last_emitted_positions[slot] = predicted
            player_record = players_record[slot]
            player_record['image'] = self._point_or_none(predicted)
            player_record['court'] = self._point_or_none(court_position)
            player_record['speed'] = float(self.current_speed[slot])
            player_record['predicted'] = True

        self.write_detection_record(frame_index, players_record, ball_image_position, detect_frame_count)
        return self.players

    def _update_player_position(self, slot, centroid, left_hand_pos, right_hand_pos, players_record):
        self.players[slot] = centroid
        self.last_emitted_positions[slot] = centroid
        self.last_positions[slot] = centroid
        self.history[slot].append(centroid)
        court_position = self.court_mapper.image_to_court(centroid)
        if court_position is not None and len(court_position) >= 2:
            court_position = np.asarray(court_position, dtype=float)
            # A player cannot cross the net. Clamp only tiny projection noise
            # inside the net dead-zone; larger crossings are prevented during
            # regional assignment.
            if slot.startswith("N") and 6.7 < court_position[1] <= 7.15:
                court_position[1] = 6.69
            elif slot.startswith("F") and 6.25 <= court_position[1] < 6.7:
                court_position[1] = 6.71
        self.court_history[slot].append(court_position)

        player_record = players_record[slot]
        player_record["image"] = self._point_or_none(centroid)
        player_record["court"] = self._point_or_none(court_position)
        player_record["speed"] = float(self.current_speed[slot])
        if left_hand_pos:
            player_record["hands"]["left"] = self._point_or_none(left_hand_pos)
        if right_hand_pos:
            player_record["hands"]["right"] = self._point_or_none(right_hand_pos)

    def _update_rally_and_match_stats(self, slot, distance, speed):
        capped_speed = round(min(speed, 8.0), 2)
        self.rally_stats[slot]["total_distance"] += distance
        self.rally_stats[slot]["max_speed"] = max(self.rally_stats[slot]["max_speed"], capped_speed)
        self.match_stats[slot]["total_distance"] += distance
        self.match_stats[slot]["max_speed"] = max(self.match_stats[slot]["max_speed"], capped_speed)
        self.current_speed[slot] = capped_speed

    def start_new_rally(self):
        for slot in self.SLOT_NAMES:
            self.rally_stats[slot] = self._empty_stats()

    def _movement_stats_for_slot(self, slot):
        history = [pos for pos in list(self.court_history[slot]) if pos is not None]
        result = {
            "current_speed": 0,
            "rally_avg_speed": 0,
            "rally_max_speed": 0,
            "rally_distance": 0,
            "match_avg_speed": 0,
            "match_max_speed": 0,
            "match_distance": 0,
            "position_count": len(history),
        }
        if len(history) < 2:
            return result

        current_time = len(history) - 1
        window_start = max(0, current_time - int(self.fps / 2))
        sample_interval = 5
        sample_points = list(range(window_start, current_time + 1, sample_interval))
        if not sample_points or sample_points[-1] != current_time:
            sample_points.append(current_time)

        distance_total = 0.0
        time_total = 0.0
        for idx1, idx2 in zip(sample_points, sample_points[1:]):
            distance = float(np.linalg.norm(np.asarray(history[idx2]) - np.asarray(history[idx1])))
            max_distance = self.max_frame_distance * (idx2 - idx1)
            if 0.05 < distance < max_distance:
                distance_total += distance
                time_total += (idx2 - idx1) / self.fps

        current_speed = distance_total / time_total if time_total else 0
        if time_total:
            self._update_rally_and_match_stats(slot, distance_total, current_speed)

        rally = self.rally_stats[slot]
        match = self.match_stats[slot]
        rally_time = rally["total_frames"] / self.fps if self.fps else 0
        match_time = match["total_frames"] / self.fps if self.fps else 0
        result.update({
            "current_speed": round(min(current_speed, 8.0), 2),
            "rally_avg_speed": round(rally["total_distance"] / rally_time, 2) if rally_time else 0,
            "rally_max_speed": round(rally["max_speed"], 2),
            "rally_distance": round(rally["total_distance"], 2),
            "match_avg_speed": round(match["total_distance"] / match_time, 2) if match_time else 0,
            "match_max_speed": round(match["max_speed"], 2),
            "match_distance": round(match["total_distance"], 2),
        })
        return result

    def get_player_movement_stats(self):
        stats = {slot: self._movement_stats_for_slot(slot) for slot in self.SLOT_NAMES}
        stats["upper"] = stats["N0"]
        stats["lower"] = stats["F0"]
        stats["_meta"] = self.get_match_format()
        return stats

    def get_player_trajectories(self):
        return {slot: list(history) for slot, history in self.history.items()}

    def close(self):
        if self.detection_writer is not None:
            self.detection_writer.close()
