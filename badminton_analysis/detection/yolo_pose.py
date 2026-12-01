class YOLOPoseProcessor:
    """Ultralytics YOLO pose processor with COCO 17 keypoint output."""

    def __init__(self, model_path="yolo11n-pose.pt", device="auto", conf=0.25,
                 imgsz=640, use_tracking=False):
        from ultralytics import YOLO

        self.model_path = model_path
        self.conf = conf
        self.imgsz = int(imgsz)
        self.use_tracking = bool(use_tracking)
        self.inference_name = "YOLO-Pose"
        if device in (None, "auto"):
            selected = "cpu"
            try:
                import torch
                if torch.cuda.is_available():
                    selected = 0
            except Exception:
                selected = "cpu"
            self.device = selected
        else:
            self.device = device

        print(f"Initializing YOLO pose model (model: {self.model_path}, device: {self.device})")
        self.model = YOLO(self.model_path)
        self.last_boxes = None
        self.last_track_ids = None

    def process_frame(self, frame):
        if self.use_tracking:
            result = self.model.track(frame, persist=True, tracker='bytetrack.yaml',
                                      conf=self.conf, imgsz=self.imgsz,
                                      device=self.device, verbose=False)[0]
        else:
            result = self.model(frame, conf=self.conf, imgsz=self.imgsz,
                                device=self.device, verbose=False)[0]
        self.last_boxes = (result.boxes.xyxy.detach().cpu().numpy()
                           if result.boxes is not None and result.boxes.xyxy is not None else None)
        self.last_track_ids = (result.boxes.id.detach().cpu().numpy().astype(int)
                               if result.boxes is not None and result.boxes.id is not None else None)
        if result.keypoints is None or result.keypoints.xy is None:
            return None, None

        keypoints = result.keypoints.xy
        scores = result.keypoints.conf
        if keypoints.shape[0] == 0:
            return None, None

        keypoints = keypoints.detach().cpu().numpy()
        scores = scores.detach().cpu().numpy() if scores is not None else None
        return keypoints, scores
