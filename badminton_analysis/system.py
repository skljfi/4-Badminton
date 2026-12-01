import os
from pathlib import Path
from tkinter import filedialog
import tkinter as tk
import time
import argparse
import ast
import json


def load_runtime_dependencies():
    """Load heavy runtime dependencies after argparse has handled --help."""
    global cv2, np, YOLO, CourtMapper, annotate_court, compute_expanded_roi, PlayerTracker
    global CourtTrajectoryVisualizer, ShuttlecockTracker
    global PlayerPoseVisualizer, StatsVisualizer, RTMPoseProcessor, YOLOPoseProcessor, TopDownPoseProcessor, vap
    global JsonlDetectionWriter, write_json, SCHEMA_VERSION, read_image

    project_root = Path(__file__).resolve().parents[1]
    yolo_config_dir = os.environ.get(
        "YOLO_CONFIG_DIR", str(project_root / ".runtime" / "ultralytics")
    )
    os.makedirs(yolo_config_dir, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", yolo_config_dir)

    try:
        import cv2 as _cv2
        import numpy as _np
        from ultralytics import YOLO as _YOLO
        from .court.mapper import CourtMapper as _CourtMapper, annotate_court as _annotate_court
        from .court.mapper import compute_expanded_roi as _compute_expanded_roi
        from .tracking.player import PlayerTracker as _PlayerTracker
        from .visualization.court_trajectory import CourtTrajectoryVisualizer as _CourtTrajectoryVisualizer
        from .detection.shuttlecock import ShuttlecockTracker as _ShuttlecockTracker
        from .visualization.player_pose import PlayerPoseVisualizer as _PlayerPoseVisualizer
        from .visualization.stats import StatsVisualizer as _StatsVisualizer
        from .detection.rtmpose import RTMPoseProcessor as _RTMPoseProcessor
        from .detection.yolo_pose import YOLOPoseProcessor as _YOLOPoseProcessor
        from .detection.topdown_pose import TopDownPoseProcessor as _TopDownPoseProcessor
        from .media import video_audio as _vap
        from .data.writer import JsonlDetectionWriter as _JsonlDetectionWriter
        from .data.writer import write_json as _write_json
        from .data.writer import SCHEMA_VERSION as _SCHEMA_VERSION
        from .image_io import read_image as _read_image
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Missing Python dependency: {exc.name}. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    cv2 = _cv2
    np = _np
    YOLO = _YOLO
    CourtMapper = _CourtMapper
    annotate_court = _annotate_court
    compute_expanded_roi = _compute_expanded_roi
    PlayerTracker = _PlayerTracker
    CourtTrajectoryVisualizer = _CourtTrajectoryVisualizer
    ShuttlecockTracker = _ShuttlecockTracker
    PlayerPoseVisualizer = _PlayerPoseVisualizer
    StatsVisualizer = _StatsVisualizer
    RTMPoseProcessor = _RTMPoseProcessor
    YOLOPoseProcessor = _YOLOPoseProcessor
    TopDownPoseProcessor = _TopDownPoseProcessor
    vap = _vap
    JsonlDetectionWriter = _JsonlDetectionWriter
    write_json = _write_json
    SCHEMA_VERSION = _SCHEMA_VERSION
    read_image = _read_image

class BadmintonAnalysisSystem:
    def __init__(self, video_path, show_display=True, 
                 show_skeletons=True, show_player_trajectories=True, 
                 show_court_trajectory=True, show_shuttlecock_trajectory=True,
                 show_player_stats=True, show_performance_stats=False, 
                 save_images=False, language='zh', output_dir=None,
                 ball_model_path='weights/yolo11s-ball.pt', template_path=None,
                 pose_mode='balanced', pose_family='rtmpose',
                 yolo_pose_model='yolo11n-pose.pt', show_pose_roi=True,
                  analysis_mode='full', detections_filename='detections.jsonl',
                  write_video=True, court_match_threshold=0.75, court_filter_margin=0.75,
                   pose_confidence=0.25, pose_imgsz=640, pose_tracking=False,
                   person_detector_model='weights/yolo11m.pt', topdown_pose_imgsz=640,
                   topdown_max_candidates=12):
        self.video_path = video_path
        self.show_display = show_display
        self.language = language
        self.template_path = template_path
        self.ball_model_path = ball_model_path
        self.pose_mode = pose_mode
        self.pose_family = pose_family
        self.yolo_pose_model = yolo_pose_model
        self.show_pose_roi = show_pose_roi
        self.analysis_mode = analysis_mode
        self.write_video = write_video
        self.detections_filename = detections_filename
        self.court_match_threshold = max(-1.0, min(1.0, float(court_match_threshold)))
        self.court_filter_margin = max(0.0, float(court_filter_margin))
        self.pose_confidence = max(0.01, min(1.0, float(pose_confidence)))
        self.pose_imgsz = max(320, int(pose_imgsz))
        self.pose_tracking = bool(pose_tracking)
        self.person_detector_model = person_detector_model
        self.topdown_pose_imgsz = max(320, int(topdown_pose_imgsz))
        self.topdown_max_candidates = max(4, int(topdown_max_candidates))


        self.show_skeletons = show_skeletons
        self.show_player_trajectories = show_player_trajectories
        self.show_court_trajectory = show_court_trajectory
        self.show_shuttlecock_trajectory = show_shuttlecock_trajectory
        self.show_player_stats = show_player_stats
        self.show_performance_stats = show_performance_stats
        self.save_images = save_images  

        if not os.path.exists(self.video_path):
            raise FileNotFoundError(
                f"Input video not found: {self.video_path}\n"
                "Pass a valid video file with --video-path."
            )
        if self.analysis_mode != 'players' and not os.path.exists(self.ball_model_path):
            raise FileNotFoundError(
                f"Ball detection model not found: {self.ball_model_path}\n"
                "Download or train a YOLO shuttlecock model and place it at "
                "weights/yolo11s-ball.pt, or pass its path with --ball-model."
            )
        
        self.rtmpose_processor = None
        if self.analysis_mode != 'shuttle':
            if self.pose_family == 'yolo-topdown':
                self.rtmpose_processor = TopDownPoseProcessor(
                    detector_path=self.person_detector_model,
                    pose_path=self.yolo_pose_model,
                    detector_conf=getattr(self, 'pose_confidence', 0.12),
                    detector_imgsz=getattr(self, 'pose_imgsz', 1280),
                    pose_imgsz=self.topdown_pose_imgsz,
                    max_candidates=self.topdown_max_candidates,
                    use_tracking=True,
                )
            elif self.pose_family == 'yolo-pose':
                self.rtmpose_processor = YOLOPoseProcessor(
                    model_path=self.yolo_pose_model,
                    conf=getattr(self, 'pose_confidence', 0.25),
                    imgsz=getattr(self, 'pose_imgsz', 640),
                    use_tracking=getattr(self, 'pose_tracking', False),
                )
            else:
                self.rtmpose_processor = RTMPoseProcessor(mode=self.pose_mode, pose_family=self.pose_family)
        self.yolo_ball_model = YOLO(self.ball_model_path) if self.analysis_mode != 'players' else None

        self.last_stats_update_frame = 0


        self.video_path = video_path
        self.video_name = os.path.basename(self.video_path)[:-4]
        self.save_dir = output_dir or os.path.join('outputs', self.video_name)
        os.makedirs(self.save_dir, exist_ok=True)
        if self.player_pose_visualizer is not None:
            zones_path = Path(self.save_dir) / 'person_exclusion_zones.json'
            try:
                zones_data = json.loads(zones_path.read_text(encoding='utf-8'))
                self.player_pose_visualizer.exclusion_zones = zones_data.get('polygons', [])
            except (OSError, ValueError, TypeError):
                self.player_pose_visualizer.exclusion_zones = []
        self.identity_mapping = None
        identity_path = Path(self.save_dir) / 'identity_correction.json'
        try:
            self.identity_mapping = json.loads(identity_path.read_text(encoding='utf-8')).get('mapping')
        except (OSError, ValueError, TypeError):
            pass
        self.images_save_dir = os.path.join(self.save_dir, 'detect_images')
        os.makedirs(self.images_save_dir, exist_ok=True)
        

        self.metadata_path = os.path.join(self.save_dir, "metadata.json")
        self.detections_path = os.path.join(self.save_dir, self.detections_filename)
        self.output_video_path = os.path.join(self.save_dir, f"detect_{self.video_name}.mp4")
        self.detection_writer = None
        

        self.player_1_hand = "right"  
        self.player_2_hand = "right"  
        self.start_time = None
        self.end_time = None
        

        self.shuttlecock_tracker = None
        if self.analysis_mode != 'players':
            self.shuttlecock_tracker = ShuttlecockTracker(
                yolo_ball_model=self.yolo_ball_model,
                trajectory_length=30,
                show_trajectory=self.show_shuttlecock_trajectory,
                show_performance_stats=False
            )
        
        self.player_pose_visualizer = None
        if self.analysis_mode != 'shuttle':
            self.player_pose_visualizer = PlayerPoseVisualizer(
                rtmpose_processor=self.rtmpose_processor,
                show_skeletons=self.show_skeletons,
                show_player_trajectories=self.show_player_trajectories,
                show_performance_stats=False,
                court_filter_margin=self.court_filter_margin,
            )
        

        self.court_trajectory_visualizer = CourtTrajectoryVisualizer()
        

        self.stats_update_interval_frames = 0
        self.cached_movement_stats = {}

        self.is_court_view_count = 0
        self.consecutive_non_court_frames = 0
        self.rally_active = False
        self.rally_count = 0
        self.rally_segments = []  # [(rally_id, start_frame, end_frame), ...]
        self._current_rally_start = 0
        self.fps = 30  
        self.court_view_frames_threshold = 5
        self.non_court_frames_threshold = 5

        self.frame_width = 0
        self.frame_height = 0
        self.performance_log_interval_frames = 150
    def process_video(self):
        """Process the input video."""
        self.start_time = time.time()

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {self.video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0:
            raise RuntimeError(f"Unable to read FPS from video: {self.video_path}")
        video_duration = total_frames / fps
        

        self.fps = fps
        self.performance_log_interval_frames = max(1, int(fps * 5))
        

        template_path = self._get_template_path()
        template_gray, template_color = self._load_template(template_path, cap)
        

        self.frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = self._setup_video_writer(self.frame_width, self.frame_height, fps) if self.write_video else None


        corners, roi_corners, mid_height = self._setup_court_annotation(template_color)
        self.court_corners = corners
        self.court_roi_corners = roi_corners

        self._write_metadata(fps, total_frames, video_duration, template_path, corners, roi_corners, mid_height)
        self.detection_writer = JsonlDetectionWriter(self.detections_path)
        

        self.court_mapper = CourtMapper(corners)
        self.player_tracker = None
        if self.player_pose_visualizer is not None:
            self.player_pose_visualizer.court_mapper = self.court_mapper
            self.player_tracker = PlayerTracker(corners=corners, threshold=mid_height, history_size=30,
                                               detection_writer=self.detection_writer, fps=fps,
                                               output_mapping=self.identity_mapping)
        

        self.stats_visualizer = StatsVisualizer(
            frame_width=self.frame_width, frame_height=self.frame_height, language=self.language
        ) if self.player_tracker is not None else None
        
        frame_count = 0
        detect_frame_count = 0


        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            frame, detect_frame_count = self._process_frame(frame, template_gray, corners, roi_corners, frame_count, out, detect_frame_count)

        # 视频结束时如果还在回合中，记录最后一个回合
        if self.rally_active:
            self.rally_segments.append((self.rally_count, self._current_rally_start, frame_count))

        # 保存回合分段数据
        match_format = self.player_tracker.get_match_format() if self.player_tracker is not None else {}
        rally_path = os.path.join(self.save_dir, "rally_segments.json")
        write_json(rally_path, {
            "fps": fps,
            "match_format": match_format,
            "rallies": [{"id": r[0], "start_frame": r[1], "end_frame": r[2],
                         "start_sec": r[1]/fps, "end_sec": r[2]/fps}
                        for r in self.rally_segments],
        })
        try:
            with open(self.metadata_path, "r", encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)
        except (OSError, ValueError):
            metadata = {}
        metadata["match_format"] = match_format
        write_json(self.metadata_path, metadata)

        self.end_time = time.time()
        processing_time = self.end_time - self.start_time
        
        print(f"\n处理完成:")
        print(f"原始视频时长: {video_duration:.2f} 秒")
        print(f"处理耗时: {processing_time:.2f} 秒")
        print(f"处理速度比: {processing_time/video_duration:.2f}x")
        
        self._cleanup(cap)

    def _write_metadata(self, fps, total_frames, video_duration, template_path, corners, roi_corners, mid_height):
        metadata = {
            "schema_version": SCHEMA_VERSION,
            "video": {
                "path": self.video_path,
                "name": self.video_name,
                "fps": float(fps),
                "total_frames": int(total_frames),
                "duration_sec": float(video_duration),
                "width": int(self.frame_width),
                "height": int(self.frame_height),
            },
            "models": {
                "shuttlecock": self.ball_model_path,
                "pose_family": self.pose_family,
                "pose": self.yolo_pose_model if self.pose_family.startswith('yolo') else self.pose_mode,
                "person_detector": self.person_detector_model if self.pose_family == 'yolo-topdown' else None,
            },
            "analysis_mode": self.analysis_mode,
            "court_match_threshold": self.court_match_threshold,
            "court": {
                "template_path": template_path,
                "corners": corners,
                "roi_corners": roi_corners,
                "mid_height": mid_height,
                "coordinate_system": {
                    "unit": "meter",
                    "width": 6.1,
                    "length": 13.4,
                },
            },
            "outputs": {
                "video": self.output_video_path if self.write_video else None,
                "detections": self.detections_path,
            },
        }
        write_json(self.metadata_path, metadata)

    def _process_frame(self, frame, template_gray, corners, roi_corners, frame_count, out, detect_frame_count):

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # frame = self.draw_court_roi(frame, corners, roi_corners)

        is_court = self.is_court_view(gray_frame, template_gray)
        
        if is_court:
            self.is_court_view_count += 1
            self.consecutive_non_court_frames = 0
        else:
            self.consecutive_non_court_frames += 1
            self.is_court_view_count = 0
            

        if self.is_court_view_count >= self.court_view_frames_threshold and not self.rally_active:
            self.rally_active = True

            self.rally_count += 1
            self._current_rally_start = frame_count

            if self.player_tracker is not None:
                self.player_tracker.start_new_rally()


        if self.consecutive_non_court_frames >= self.non_court_frames_threshold and self.rally_active:
            self.rally_active = False
            self.rally_segments.append((self.rally_count, self._current_rally_start, frame_count))

            if self.shuttlecock_tracker is not None:
                self.shuttlecock_tracker.clear_trajectory()


        if not is_court:
            if out is not None:
                out.write(frame)
            return frame, detect_frame_count

        detect_frame_count += 1

        x1, y1 = roi_corners[0]
        x2, y2 = roi_corners[1]
        roi = frame[y1:y2, x1:x2]
        if self.show_pose_roi and self.player_pose_visualizer is not None:
            cv2.rectangle(frame, roi_corners[0], roi_corners[1], (255, 0, 0), 2)
            cv2.putText(frame, "Pose ROI", (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)


        centroids, point_left_hands, point_right_hands = [], {}, {}
        pose_elapsed = 0.0
        if self.player_pose_visualizer is not None:
            pose_t0 = time.time()
            centroids, point_left_hands, point_right_hands = self.player_pose_visualizer.detect_players(roi, x1, y1)
            pose_elapsed = time.time() - pose_t0

        ball_position = [0, 0]
        ball_elapsed = 0.0
        if self.shuttlecock_tracker is not None:
            ball_t0 = time.time()
            detected_ball_position = self.shuttlecock_tracker.detect_ball(frame, roi_corners=roi_corners)
            ball_elapsed = time.time() - ball_t0
            ball_position = self.shuttlecock_tracker.update_trajectory(detected_ball_position, roi_corners)
        

        shuttle_draw_elapsed = 0.0
        if self.shuttlecock_tracker is not None and self.write_video:
            shuttle_draw_t0 = time.time()
            self.shuttlecock_tracker.handle_visualization(frame)
            shuttle_draw_elapsed = time.time() - shuttle_draw_t0
        

        if self.player_tracker is not None:
            self.player_tracker.update(frame_count, centroids, ball_position,
                                       point_left_hands, point_right_hands, detect_frame_count,
                                       appearance_features=self.player_pose_visualizer.appearance_features,
                                       track_ids=self.player_pose_visualizer.track_ids)
        else:
            self.detection_writer.write({
                "schema_version": "1.1",
                "frame": int(frame_count),
                "time_sec": round(frame_count / self.fps, 6),
                "detect_frame": int(detect_frame_count),
                "players": {},
                "shuttlecock": {"image": None if ball_position == [0, 0] else ball_position},
            })
        

        if self.player_tracker is not None and (frame_count == 1 or not self.cached_movement_stats):
            self.cached_movement_stats = self.player_tracker.get_player_movement_stats()
            self.stats_update_interval_frames = int(self.player_tracker.fps * 0.5)

        if (self.player_tracker is not None and self.stats_update_interval_frames > 0
                and frame_count - self.last_stats_update_frame >= self.stats_update_interval_frames):

            self.cached_movement_stats = self.player_tracker.get_player_movement_stats()
            self.last_stats_update_frame = frame_count


        should_log_performance = (
            self.show_performance_stats
            and self.performance_log_interval_frames > 0
            and frame_count % self.performance_log_interval_frames == 0
        )

        players_draw_elapsed = 0.0
        if self.player_pose_visualizer is not None and self.write_video:
            t0 = time.time()
            self.player_pose_visualizer.draw_players(
                frame=frame,
                player_tracker=self.player_tracker,
                cached_movement_stats=self.cached_movement_stats,
                stats_visualizer=self.stats_visualizer if self.show_player_stats else None,
                rally_count=self.rally_count
            )
            players_draw_elapsed = time.time() - t0
        

        court_draw_elapsed = 0.0
        if self.show_court_trajectory and self.player_tracker is not None and self.write_video:
            t0 = time.time()
            frame = self.court_trajectory_visualizer.draw_overlay(frame, self.player_tracker.court_history)
            t1 = time.time()
            court_draw_elapsed = t1 - t0

        if should_log_performance:
            print(
                f"Frame {frame_count}: pose {pose_elapsed:.2f}s, "
                f"shuttlecock {ball_elapsed:.2f}s, "
                f"shuttle draw {shuttle_draw_elapsed:.2f}s, "
                f"players draw {players_draw_elapsed:.2f}s, "
                f"court draw {court_draw_elapsed:.2f}s"
            )
        

        if frame is not None:
            if self.show_display:
                cv2.imshow('frame', frame)
                cv2.waitKey(1)
            if out is not None:
                out.write(frame)

            if self.save_images:
                cv2.imwrite(os.path.join(self.images_save_dir, f"{frame_count}.png"), frame)
        return frame, detect_frame_count

    def _get_template_path(self):
        """Get the court template image path."""
        if self.template_path:
            if not os.path.exists(self.template_path):
                raise FileNotFoundError(
                    f"Court template image not found: {self.template_path}"
                )
            return self.template_path

        try:
            root = tk.Tk()
            root.withdraw()
            template_path = filedialog.askopenfilename(
                title="Select court template image",
                filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
            )
            root.destroy()
        except Exception as exc:
            raise RuntimeError(
                "Unable to open the template picker. In headless environments, "
                "pass a court template image path with --template-path."
            ) from exc

        if not template_path:
            raise RuntimeError(
                "No court template image selected. Pass --template-path to run "
                "without the file picker."
            )
        return template_path

    def _load_template(self, template_path, cap):
        """Load and resize the court template image."""
        template_gray = read_image(template_path, cv2.IMREAD_GRAYSCALE)
        template_color = read_image(template_path, cv2.IMREAD_COLOR)
        if template_gray is None or template_color is None:
            raise RuntimeError(f"Unable to read court template image: {template_path}")
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        template_gray = cv2.resize(template_gray, (frame_width, frame_height))
        template_color = cv2.resize(template_color, (frame_width, frame_height))
        
        return template_gray, template_color

    def _setup_video_writer(self, frame_width, frame_height, fps):

        self.temp_output_video_path = os.path.join(self.save_dir, f"temp_detect_{self.video_name}.mp4")
        

        self.video_writer = vap.setup_video_writer(
            frame_width=frame_width,
            frame_height=frame_height,
            fps=fps,
            temp_output_path=self.temp_output_video_path
        )
        
        return self.video_writer

    def _setup_court_annotation(self, template_color):
        """Set up court annotation."""

        if os.path.exists(os.path.join(self.save_dir, 'court_annotations.txt')):
            with open(os.path.join(self.save_dir, 'court_annotations.txt'), 'r') as f:
                corners = ast.literal_eval(f.readline().split('=', 1)[1])
                roi_corners = ast.literal_eval(f.readline().split('=', 1)[1])
                mid_height = ast.literal_eval(f.readline().split('=', 1)[1])
                if (not roi_corners or len(roi_corners) != 2
                        or roi_corners[0][0] >= roi_corners[1][0]
                        or roi_corners[0][1] >= roi_corners[1][1]):
                    roi_corners = compute_expanded_roi(corners, template_color.shape)
        else:
            auto_preview_path = os.path.join(self.save_dir, 'auto_court_preview.png')
            corners, roi_corners, mid_height = annotate_court(template_color, auto_preview_path=auto_preview_path)
       
        if not corners or not roi_corners or len(corners) != 4 or len(roi_corners) != 2:
            raise RuntimeError("Court annotation is incomplete: click 4 court corners in order. ROI is generated automatically.")

        with open(os.path.join(self.save_dir, 'court_annotations.txt'), 'w') as f:
            f.write(f"corners={corners}\n")
            f.write(f"roi_corners={roi_corners}\n")
            f.write(f"mid_height={mid_height}\n")
        return corners, roi_corners, mid_height

    def _cleanup(self, cap):
        """Clean up resources and merge audio when needed."""
        if self.detection_writer is not None:
            self.detection_writer.close()
            self.detection_writer = None

        if hasattr(self, 'video_writer') and self.video_writer is not None:
            self.video_writer.release()
            time.sleep(1)

        cap.release()

        if self.show_display:
            cv2.destroyAllWindows()

        if not self.write_video:
            return

        if hasattr(self, 'keep_audio') and self.keep_audio:
            vap.process_video_with_audio(
                video_path=self.video_path,
                temp_video_path=self.temp_output_video_path,
                output_path=self.output_video_path,
                save_dir=self.save_dir
            )
        else:
            vap.process_video_without_audio(
                temp_video_path=self.temp_output_video_path,
                output_path=self.output_video_path
            )

    def analyze_shuttlecock(self, roi_corners, corners):
        """Hit-point analysis is currently disabled."""
        raise RuntimeError(
            "Hit-point analysis is disabled until it is migrated to detections.jsonl."
        )

    def is_court_view(self, frame, template_gray, threshold=None):
        """Return whether the frame matches the court template."""
        result = cv2.matchTemplate(frame, template_gray, cv2.TM_CCOEFF_NORMED)
        active_threshold = self.court_match_threshold if threshold is None else threshold
        return np.max(result) >= active_threshold

    def draw_court_roi(self, frame, corners, roi_corners):
        self.court_mapper = CourtMapper(corners)
        overlay, mid_height_int = self.court_mapper.draw_court_overlay(frame)
        cv2.rectangle(overlay, roi_corners[0], roi_corners[1], (255, 0, 0), 2)
        return overlay
