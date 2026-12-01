import time

import cv2
import numpy as np

from ..detection.rtmpose import RTMPoseProcessor


class PlayerPoseVisualizer:
    """Detect, filter, and draw player pose keypoints."""

    def __init__(
        self,
        rtmpose_processor=None,
        show_skeletons=True,
        show_player_trajectories=True,
        show_performance_stats=False,
        court_filter_margin=0.75,
        exclusion_zones=None,
    ):
        self.rtmpose_processor = rtmpose_processor or RTMPoseProcessor()
        self.show_skeletons = show_skeletons
        self.show_player_trajectories = show_player_trajectories
        self.show_performance_stats = show_performance_stats
        self.current_pose_data = None
        self.appearance_features = {}
        self.track_ids = {}
        self.court_mapper = None
        self.court_filter_margin = court_filter_margin
        self.exclusion_zones = list(exclusion_zones or [])

        self.skeleton_connections = [
            (5, 6),
            (5, 7),
            (7, 9),
            (6, 8),
            (8, 10),
            (5, 11),
            (6, 12),
            (11, 12),
            (11, 13),
            (13, 15),
            (12, 14),
            (14, 16),
        ]

    def detect_players(self, roi, x1, y1, court_mapper=None):
        centroids = []
        point_left_hands = {}
        point_right_hands = {}
        self.appearance_features = {}
        self.track_ids = {}

        t0 = time.time()
        set_context = getattr(self.rtmpose_processor, 'set_court_context', None)
        if set_context is not None:
            set_context(court_mapper or self.court_mapper, (x1, y1))
        keypoints_all, _confidence_scores = self.rtmpose_processor.process_frame(roi)
        if self.show_performance_stats:
            inference_name = getattr(self.rtmpose_processor, "inference_name", "Pose")
            print(f"{inference_name} inference took {time.time() - t0:.2f} sec")

        if keypoints_all is None:
            self.current_pose_data = None
            return centroids, point_left_hands, point_right_hands

        persons = self._normalize_people(keypoints_all)
        filtered_people = []
        active_court_mapper = court_mapper or self.court_mapper

        pose_boxes = getattr(self.rtmpose_processor, 'last_boxes', None)
        pose_track_ids = getattr(self.rtmpose_processor, 'last_track_ids', None)
        for person_index, kp in enumerate(persons):
            kp_arr = np.asarray(kp)
            if kp_arr.ndim != 2 or kp_arr.shape[0] < 17 or kp_arr.shape[1] < 2:
                continue

            anchor = self._estimate_court_anchor(kp_arr)
            if anchor is None and pose_boxes is not None and person_index < len(pose_boxes):
                visible_count = sum(kp_arr[index, 0] > 1 and kp_arr[index, 1] > 1
                                    for index in range(min(17, len(kp_arr))))
                box = np.asarray(pose_boxes[person_index], dtype=float)
                if visible_count >= 6 and box.shape[0] >= 4 and box[2] - box[0] >= 10 and box[3] - box[1] >= 25:
                    # For a player cropped by the image edge, the pose may not
                    # contain knees/ankles. The detector box bottom is a useful
                    # conservative floor proxy and is still court-filtered.
                    anchor = np.asarray([(box[0] + box[2]) / 2, min(float(box[3]), roi.shape[0] - 1)])
            if anchor is None:
                continue
            mid_point = (
                float(anchor[0] + x1),
                float(anchor[1] + y1),
            )
            if not self._is_on_court(mid_point, active_court_mapper):
                continue

            filtered_people.append(kp_arr)
            centroids.append(mid_point)
            if pose_track_ids is not None and person_index < len(pose_track_ids):
                track_id = int(pose_track_ids[person_index])
                if track_id >= 0:
                    self.track_ids[mid_point[1]] = track_id
            torso_indices = [index for index in (5, 6, 11, 12)
                             if kp_arr[index, 0] > 1 and kp_arr[index, 1] > 1]
            if len(torso_indices) >= 3:
                torso = kp_arr[torso_indices]
                tx1, ty1 = np.floor(torso.min(axis=0)).astype(int)
                tx2, ty2 = np.ceil(torso.max(axis=0)).astype(int)
                pad_x = max(2, int((tx2 - tx1) * .12))
                pad_y = max(2, int((ty2 - ty1) * .08))
                tx1, ty1 = max(0, tx1 - pad_x), max(0, ty1 - pad_y)
                tx2, ty2 = min(roi.shape[1], tx2 + pad_x + 1), min(roi.shape[0], ty2 + pad_y + 1)
                crop = roi[ty1:ty2, tx1:tx2]
                if crop.size:
                    self.appearance_features[mid_point[1]] = self._appearance_descriptor(crop)

            lh = kp_arr[9]
            rh = kp_arr[10]
            if lh[0] > 1 and lh[1] > 1:
                point_left_hands[mid_point[1]] = (int(lh[0] + x1), int(lh[1] + y1))
            if rh[0] > 1 and rh[1] > 1:
                point_right_hands[mid_point[1]] = (int(rh[0] + x1), int(rh[1] + y1))

        if filtered_people:
            self.current_pose_data = {
                "keypoints": np.asarray(filtered_people),
                "offset_x": x1,
                "offset_y": y1,
            }
        else:
            self.current_pose_data = None

        return centroids, point_left_hands, point_right_hands

    @staticmethod
    def _appearance_descriptor(crop):
        """Compact clothing descriptor used for frame-to-frame ReID."""
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        height = hsv.shape[0]
        parts = (hsv[:max(1, height // 2)], hsv[height // 2:])
        descriptor = []
        for part in parts:
            if not part.size:
                descriptor.extend([0.0] * 64)
                continue
            hist = cv2.calcHist([part], [0, 1], None, [8, 8], [0, 180, 0, 256])
            hist = cv2.normalize(hist, None, norm_type=cv2.NORM_L2).reshape(-1)
            descriptor.extend(hist.tolist())
        return np.asarray(descriptor, dtype=float)

    @staticmethod
    def _estimate_court_anchor(keypoints):
        """Estimate a player's floor point from a partially visible body."""
        points = np.asarray(keypoints, dtype=float)

        def valid(index):
            return index < len(points) and points[index, 0] > 1 and points[index, 1] > 1

        visible_count = sum(valid(index) for index in range(min(17, len(points))))
        ankles = [points[index] for index in (15, 16) if valid(index)]
        if len(ankles) == 2:
            return np.mean(ankles, axis=0) + np.asarray([0.0, 10.0])
        if len(ankles) == 1 and visible_count >= 5:
            return ankles[0] + np.asarray([0.0, 10.0])

        hips = [points[index] for index in (11, 12) if valid(index)]
        knees = [points[index] for index in (13, 14) if valid(index)]
        shoulders = [points[index] for index in (5, 6) if valid(index)]
        if visible_count < 8 or not hips or not knees or not shoulders:
            return None

        # Extrapolate one lower-leg length below the visible knees. This is
        # intentionally conservative and is accepted only if the resulting
        # point still lies inside the calibrated court.
        leg_lengths = []
        for hip_index, knee_index in ((11, 13), (12, 14)):
            if valid(hip_index) and valid(knee_index):
                leg_lengths.append(float(np.linalg.norm(points[knee_index] - points[hip_index])))
        visible = points[[index for index in range(min(17, len(points))) if valid(index)]]
        body_height = float(visible[:, 1].max() - visible[:, 1].min()) if len(visible) else 0.0
        extension = np.median(leg_lengths) if leg_lengths else body_height * .22
        extension = max(8.0, min(float(extension), max(12.0, body_height * .35)))
        return np.asarray([float(np.mean([point[0] for point in knees])),
                           float(max(point[1] for point in knees) + extension + 6.0)])

    def _normalize_people(self, keypoints):
        if isinstance(keypoints, np.ndarray):
            if keypoints.ndim == 2:
                return [keypoints]
            if keypoints.ndim == 3:
                return [keypoints[i] for i in range(keypoints.shape[0])]
            return []
        if isinstance(keypoints, (list, tuple)):
            return list(keypoints)
        return []

    def _is_on_court(self, image_point, court_mapper):
        for polygon in self.exclusion_zones:
            points = np.asarray(polygon, dtype=np.float32)
            if len(points) >= 3 and cv2.pointPolygonTest(
                    points, (float(image_point[0]), float(image_point[1])), False) >= 0:
                return False
        if court_mapper is None:
            return True
        court_position = court_mapper.image_to_court(image_point)
        if court_position is None or len(court_position) < 2:
            return False
        x, y = float(court_position[0]), float(court_position[1])
        margin = self.court_filter_margin
        return -margin <= x <= 6.1 + margin and -margin <= y <= 13.4 + margin

    def draw_players(self, frame, player_tracker, cached_movement_stats, stats_visualizer=None, rally_count=0):
        if self.show_skeletons and self.current_pose_data is not None:
            t0 = time.time()
            self._draw_skeleton_on_frame(
                frame,
                self.current_pose_data["keypoints"],
                self.current_pose_data["offset_x"],
                self.current_pose_data["offset_y"],
            )
            if self.show_performance_stats:
                print(f"Drawing skeleton took {time.time() - t0:.2f} sec")

        t0 = time.time()
        occupied_labels = []
        for position, player in player_tracker.players.items():
            if player is None:
                continue

            color = getattr(player_tracker, "SLOT_COLORS", {}).get(position, (255, 255, 255))
            point = tuple(map(int, player))
            cv2.circle(frame, point, 6, color, -1, cv2.LINE_AA)
            label = player_tracker.get_focus_label(position) if hasattr(player_tracker, 'get_focus_label') else position
            # Put a high-contrast label above the feet/centroid so trajectories
            # cannot cover it. Scale with output resolution.
            font_scale = max(0.65, frame.shape[1] / 1600.0)
            thickness = max(2, int(frame.shape[1] / 900))
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                                         font_scale, thickness)
            label_x = max(4, min(frame.shape[1] - text_w - 8, point[0] - text_w // 2))
            label_y = max(text_h + 8, point[1] - max(48, int(frame.shape[0] * 0.10)))
            box = [label_x - 5, label_y - text_h - 5,
                   label_x + text_w + 5, label_y + baseline + 5]
            # When partners overlap in the camera view, stack their labels
            # instead of drawing unreadable text on top of each other.
            for _ in range(4):
                overlaps = any(not (box[2] < other[0] or box[0] > other[2]
                                    or box[3] < other[1] or box[1] > other[3])
                               for other in occupied_labels)
                if not overlaps:
                    break
                label_y = max(text_h + 8, label_y - text_h - baseline - 12)
                box = [label_x - 5, label_y - text_h - 5,
                       label_x + text_w + 5, label_y + baseline + 5]
            occupied_labels.append(box)
            overlay = frame.copy()
            cv2.rectangle(overlay, (box[0], box[1]), (box[2], box[3]), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
            cv2.putText(frame, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

            if self.show_player_trajectories:
                history = list(player_tracker.history.get(position, []))
                for i, pos in enumerate(history):
                    if pos is None:
                        continue
                    radius = int(2 + (i / len(history)) * 3) if history else 2
                    cv2.circle(frame, tuple(map(int, pos)), radius, color, -1, cv2.LINE_AA)

        if self.show_performance_stats:
            print(f"Drawing players and trajectories took {time.time() - t0:.2f} sec")

        if stats_visualizer is not None:
            t0 = time.time()
            stats_visualizer.draw_player_stats(frame, cached_movement_stats, rally_count)
            if self.show_performance_stats:
                print(f"Drawing player stats took {time.time() - t0:.2f} sec")

    def _draw_skeleton_on_frame(self, frame, keypoints, offset_x, offset_y):
        for person in self._normalize_people(keypoints):
            person_arr = np.asarray(person)
            if person_arr.ndim != 2 or person_arr.shape[1] < 2:
                continue

            keypoint_count = person_arr.shape[0]
            for a, b in self.skeleton_connections:
                if a >= keypoint_count or b >= keypoint_count:
                    continue
                x1, y1 = float(person_arr[a, 0]), float(person_arr[a, 1])
                x2, y2 = float(person_arr[b, 0]), float(person_arr[b, 1])
                if x1 > 1 and y1 > 1 and x2 > 1 and y2 > 1:
                    pt1 = (int(x1 + offset_x), int(y1 + offset_y))
                    pt2 = (int(x2 + offset_x), int(y2 + offset_y))
                    cv2.line(frame, pt1, pt2, (255, 191, 0), 2, cv2.LINE_AA)

            for i in range(keypoint_count):
                x_raw, y_raw = float(person_arr[i, 0]), float(person_arr[i, 1])
                if x_raw > 1 and y_raw > 1:
                    cv2.circle(frame, (int(x_raw + offset_x), int(y_raw + offset_y)), 3, (255, 128, 0), -1, cv2.LINE_AA)

    def get_current_pose_data(self):
        return self.current_pose_data
