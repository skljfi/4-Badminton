import cv2
import numpy as np


class TopDownPoseProcessor:
    """Person detector followed by per-person top-down pose inference."""

    def __init__(self, detector_path, pose_path="yolo11n-pose.pt", device="auto",
                 detector_conf=0.12, detector_imgsz=1280, pose_imgsz=640,
                 max_candidates=12, use_tracking=True):
        from ultralytics import YOLO

        if device in (None, "auto"):
            selected = "cpu"
            try:
                import torch
                if torch.cuda.is_available():
                    selected = 0
            except Exception:
                pass
            self.device = selected
        else:
            self.device = device
        self.detector = YOLO(detector_path)
        self.pose = YOLO(pose_path)
        self.detector_conf = float(detector_conf)
        self.detector_imgsz = int(detector_imgsz)
        self.pose_imgsz = int(pose_imgsz)
        self.max_candidates = max(4, int(max_candidates))
        self.use_tracking = bool(use_tracking)
        self.inference_name = "YOLO-Detector + TopDown-Pose"
        self.last_boxes = None
        self.last_track_ids = None
        self.last_detection_scores = None
        self.court_mapper = None
        self.offset = (0, 0)

    def set_court_context(self, court_mapper, offset=(0, 0)):
        self.court_mapper = court_mapper
        self.offset = tuple(offset)

    def _is_court_candidate(self, box):
        if self.court_mapper is None:
            return True
        x1, _y1, x2, y2 = box
        point = [float((x1 + x2) / 2 + self.offset[0]),
                 float(y2 + self.offset[1])]
        court = self.court_mapper.image_to_court(point)
        if court is None or len(court) < 2:
            return False
        return (-0.15 <= float(court[0]) <= 6.25 and
                -0.25 <= float(court[1]) <= 13.65)

    def _detect(self, frame):
        kwargs = dict(classes=[0], conf=self.detector_conf, iou=.65,
                      imgsz=self.detector_imgsz, device=self.device, verbose=False)
        if self.use_tracking:
            return self.detector.track(frame, persist=True, tracker="bytetrack.yaml", **kwargs)[0]
        return self.detector(frame, **kwargs)[0]

    def process_frame(self, frame):
        detection = self._detect(frame)
        if detection.boxes is None or detection.boxes.xyxy is None:
            self.last_boxes = None
            self.last_track_ids = None
            return None, None

        boxes = detection.boxes.xyxy.detach().cpu().numpy()
        scores = detection.boxes.conf.detach().cpu().numpy()
        if detection.boxes.id is not None:
            track_ids = detection.boxes.id.detach().cpu().numpy().astype(int)
        else:
            track_ids = np.full(len(boxes), -1, dtype=int)

        candidates = []
        frame_area = max(1, frame.shape[0] * frame.shape[1])
        for index, (box, score) in enumerate(zip(boxes, scores)):
            if not self._is_court_candidate(box):
                continue
            x1, y1, x2, y2 = box
            area = max(0.0, (x2 - x1) * (y2 - y1)) / frame_area
            rank = float(score) + min(.30, np.sqrt(area) * 1.4)
            candidates.append((rank, index))
        candidates.sort(reverse=True)
        selected = [index for _rank, index in candidates[:self.max_candidates]]

        crops, crop_meta = [], []
        height, width = frame.shape[:2]
        for index in selected:
            x1, y1, x2, y2 = boxes[index]
            pad_x = max(6.0, (x2 - x1) * .10)
            pad_y = max(6.0, (y2 - y1) * .06)
            ix1, iy1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
            ix2, iy2 = min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y))
            crop = frame[iy1:iy2, ix1:ix2]
            if crop.size and crop.shape[0] >= 24 and crop.shape[1] >= 12:
                crops.append(crop)
                crop_meta.append((index, ix1, iy1, ix2, iy2))

        if not crops:
            self.last_boxes = None
            self.last_track_ids = None
            return None, None

        results = self.pose(crops, conf=.08, imgsz=self.pose_imgsz,
                            device=self.device, verbose=False)
        people, confidences, accepted_boxes, accepted_ids, accepted_scores = [], [], [], [], []
        for result, meta in zip(results, crop_meta):
            index, ix1, iy1, _ix2, _iy2 = meta
            if result.keypoints is None or result.keypoints.xy is None:
                continue
            keypoints = result.keypoints.xy.detach().cpu().numpy()
            if not len(keypoints):
                continue
            pose_scores = result.boxes.conf.detach().cpu().numpy()
            pose_boxes = result.boxes.xyxy.detach().cpu().numpy()
            crop_center = np.asarray([(_ix2 - ix1) / 2, (_iy2 - iy1) / 2], dtype=float)
            diagonal = max(1.0, float(np.hypot(_ix2 - ix1, _iy2 - iy1)))
            centers = np.column_stack(((pose_boxes[:, 0] + pose_boxes[:, 2]) / 2,
                                       (pose_boxes[:, 1] + pose_boxes[:, 3]) / 2))
            center_penalty = np.linalg.norm(centers - crop_center, axis=1) / diagonal
            # A crop can include a nearby partner. Prefer the pose centered in
            # the detector box instead of returning that same partner twice.
            best = int(np.argmax(pose_scores - center_penalty * .55))
            points = keypoints[best].astype(float)
            points[:, 0] += ix1
            points[:, 1] += iy1
            people.append(points)
            keypoint_conf = result.keypoints.conf
            if keypoint_conf is not None:
                confidences.append(keypoint_conf[best].detach().cpu().numpy())
            else:
                confidences.append(np.zeros(points.shape[0], dtype=float))
            accepted_boxes.append(boxes[index])
            accepted_ids.append(track_ids[index])
            accepted_scores.append(scores[index])

        if not people:
            self.last_boxes = None
            self.last_track_ids = None
            return None, None
        self.last_boxes = np.asarray(accepted_boxes, dtype=float)
        self.last_track_ids = np.asarray(accepted_ids, dtype=int)
        self.last_detection_scores = np.asarray(accepted_scores, dtype=float)
        return np.asarray(people), np.asarray(confidences)
