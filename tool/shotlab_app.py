from flask import Flask, request, jsonify, send_from_directory, send_file, Response, abort, session
from flask_cors import CORS
import cv2
import numpy as np
import time
import base64
import io
import json
import smtplib
import math
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
import os
from concurrent.futures import ThreadPoolExecutor
import boto3
from botocore.exceptions import ClientError
import requests
from collections import defaultdict
import uuid
import mimetypes
import re
import bisect
from ultralytics import YOLO
import supervision as sv
from config import Config
from storage.s3_storage import ShotLabS3Storage
from detection.court_calibration import CourtCalibrator, COURT_LANDMARKS
from outcome_classifier import IntelligentOutcomeClassifier, estimate_camera_position

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("Warning: MediaPipe not available. Install it with: pip install mediapipe")

try:
    from fastdtw import fastdtw
    from scipy.spatial.distance import euclidean
    DTW_AVAILABLE = True
except ImportError:
    DTW_AVAILABLE = False
    print("Warning: fastdtw not available. Install it with: pip install fastdtw")

SUPERVISION_AVAILABLE = True

try:
    from roboflow import Roboflow
    ROBOFLOW_AVAILABLE = True
except ImportError:
    ROBOFLOW_AVAILABLE = False
    print("Warning: Roboflow not available. Install it with: pip install roboflow")

# Direct integration of AI-Basketball-Shot-Detection-Tracker
# Use it EXACTLY as it runs in the other window - import the Flask app and detector directly

try:
    import sys
    import threading
    # Add AI-Basketball-Shot-Detection-Tracker folder to path
    tracker_folder = os.path.join(os.path.dirname(__file__), 'AI-Basketball-Shot-Detection-Tracker')
    if os.path.exists(tracker_folder):
        sys.path.insert(0, tracker_folder)
        print("=" * 60)
        print("AI-Basketball-Shot-Detection-Tracker Direct Integration")
        print("=" * 60)
        print(f"✓ Found AI-Basketball-Shot-Detection-Tracker folder at: {tracker_folder}")
        
        # Import the original Flask app and detector - use EXACTLY as written
        import shot_detector_web_simple as tracker_module
        from shot_detector_web_simple import ShotDetectorWeb
        
        print("✓ Successfully imported from AI-Basketball-Shot-Detection-Tracker")
        print("=" * 60)
        
        YOLOV8_AVAILABLE = True
        
    else:
        YOLOV8_AVAILABLE = False
        print(f"✗ Warning: AI-Basketball-Shot-Detection-Tracker folder not found at {tracker_folder}")
            
except ImportError as e:
    YOLOV8_AVAILABLE = False
    print(f"Warning: Could not import from AI-Basketball-Shot-Detection-Tracker: {e}")
    import traceback
    traceback.print_exc()
except Exception as e:
    YOLOV8_AVAILABLE = False
    print(f"Warning: Error importing AI-Basketball-Shot-Detection-Tracker: {e}")
    import traceback
    traceback.print_exc()

# Use the detector from the original module - initialize it the SAME way as original (line 1832)
# We'll initialize it when needed, but use the original module's detector variable

# Configure Flask to serve from project root for landing page
from pathlib import Path
project_root = Path(__file__).parent.parent  # Go up from tool/ to project root

app = Flask(__name__, static_folder='static')  # Default static folder for tool
CORS(app, resources={r"/api/*": {"origins": "*", "methods": ["GET", "POST", "OPTIONS"], "allow_headers": ["Content-Type"]}})

# Initialize detection and storage lazily to avoid startup delays.
print("Initializing ShotLab detection models...")
shotlab_detector = None
training_storage = None
training_executor = ThreadPoolExecutor(max_workers=2)
face_cascade = None


# Configure upload folder (EXACT COPY from original shot_detector_web_simple.py)
app.config['UPLOAD_FOLDER'] = str(project_root / 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
app.secret_key = os.environ.get('SHOTLAB_SECRET_KEY', os.environ.get('FLASK_SECRET_KEY', 'shotlab-dev-secret'))

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Note: Root static files will be handled after route definitions to avoid conflicts

# ====================== CONFIG / CONSTANTS ======================

# Email Configuration - Brevo (formerly Sendinblue) - EASIER SETUP!
# Set these environment variables:
BREVO_API_KEY = os.environ.get('BREVO_API_KEY', '')
BREVO_SENDER_EMAIL = os.environ.get('BREVO_SENDER_EMAIL', 'shotsyncbasketball@gmail.com')
BREVO_SENDER_NAME = os.environ.get('BREVO_SENDER_NAME', 'Shot Sync')

# Fallback to AWS SES if Brevo not configured
AWS_ACCESS_KEY_ID = os.environ.get('AWS_ACCESS_KEY_ID', '')
AWS_SECRET_ACCESS_KEY = os.environ.get('AWS_SECRET_ACCESS_KEY', '')
AWS_REGION = os.environ.get('AWS_REGION', 'us-east-2')
FROM_EMAIL = os.environ.get('FROM_EMAIL', 'shotsyncbasketball@gmail.com')

# Initialize SES client (fallback)
ses_client = None
if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY and not BREVO_API_KEY:
    try:
        ses_client = boto3.client(
            'ses',
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
            region_name=AWS_REGION
        )
    except Exception as e:
        print(f"Warning: Could not initialize AWS SES client: {e}")
        ses_client = None

if MEDIAPIPE_AVAILABLE:
    mp_pose = mp.solutions.pose
    POSE_CONNECTIONS = list(mp_pose.POSE_CONNECTIONS)
    pose = mp_pose.Pose(
        model_complexity=2,
        static_image_mode=False,
        smooth_landmarks=True,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )
else:
    mp_pose = None
    POSE_CONNECTIONS = []
    pose = None

# ====================== SHOTLAB MODEL CONFIG ======================

SHOTLAB_FRAME_STRIDE = int(os.environ.get('SHOTLAB_FRAME_STRIDE', '3'))
SHOTLAB_BALL_CONFIDENCE = float(os.environ.get('SHOTLAB_BALL_CONFIDENCE', str(Config.BALL_CONFIDENCE)))
SHOTLAB_COURT_CONFIDENCE = int(os.environ.get('SHOTLAB_COURT_CONFIDENCE', '40'))
SHOTLAB_RIM_CONFIDENCE = float(os.environ.get('SHOTLAB_RIM_CONFIDENCE', str(Config.RIM_CONFIDENCE)))
SHOTLAB_REQUEST_TIMEOUT = float(os.environ.get('SHOTLAB_REQUEST_TIMEOUT', '20'))
SHOTLAB_BALL_TIMEOUT_LIMIT = int(os.environ.get('SHOTLAB_BALL_TIMEOUT_LIMIT', '5'))
SHOTLAB_SHOT_MIN_GAP_SECONDS = float(os.environ.get('SHOTLAB_SHOT_MIN_GAP_SECONDS', '1.0'))
SHOTLAB_SHOT_MAX_DURATION_SECONDS = float(os.environ.get('SHOTLAB_SHOT_MAX_DURATION_SECONDS', '3.5'))
SHOTLAB_PRE_FOLLOW_MAX_GAP_SECONDS = float(os.environ.get('SHOTLAB_PRE_FOLLOW_MAX_GAP_SECONDS', '2.5'))
SHOTLAB_NEUTRAL_GRACE_SECONDS = float(os.environ.get('SHOTLAB_NEUTRAL_GRACE_SECONDS', '0.35'))
SHOTLAB_REQUIRE_JUMP = os.environ.get('SHOTLAB_REQUIRE_JUMP', '1') != '0'
SHOTLAB_JUMP_MIN_FRAC = float(os.environ.get('MIN_JUMP_HEIGHT', os.environ.get('SHOTLAB_JUMP_MIN_FRAC', '0.012')))
SHOTLAB_JUMP_MIN_FRAMES = int(os.environ.get('SHOTLAB_JUMP_MIN_FRAMES', '3'))
SHOTLAB_MIN_SHOT_DURATION_FRAMES = int(os.environ.get('MIN_SHOT_DURATION_FRAMES', '0'))
SHOTLAB_RELEASE_SEARCH_WINDOW_SECONDS = float(os.environ.get('SHOTLAB_RELEASE_SEARCH_WINDOW_SECONDS', '0.75'))
SHOTLAB_BALL_STRIDE = int(os.environ.get('SHOTLAB_BALL_STRIDE', '1'))
SHOTLAB_BALL_WINDOW_BEFORE_SECONDS = float(os.environ.get('SHOTLAB_BALL_WINDOW_BEFORE_SECONDS', '1.2'))
SHOTLAB_BALL_WINDOW_AFTER_SECONDS = float(os.environ.get('SHOTLAB_BALL_WINDOW_AFTER_SECONDS', '3.0'))
SHOTLAB_OUTCOME_WINDOW_AFTER_SECONDS = float(os.environ.get('SHOTLAB_OUTCOME_WINDOW_AFTER_SECONDS', '2.5'))
SHOTLAB_BALL_VALIDATE_PRE_SECONDS = float(os.environ.get('SHOTLAB_BALL_VALIDATE_PRE_SECONDS', '0.25'))
SHOTLAB_BALL_VALIDATE_POST_SECONDS = float(os.environ.get('SHOTLAB_BALL_VALIDATE_POST_SECONDS', '1.2'))
SHOTLAB_BALL_VALIDATE_MIN_POINTS = int(os.environ.get('SHOTLAB_BALL_VALIDATE_MIN_POINTS', '3'))
SHOTLAB_BALL_VALIDATE_REQUIRE_ARC = os.environ.get('SHOTLAB_BALL_VALIDATE_REQUIRE_ARC', '1') != '0'
SHOTLAB_BALL_VALIDATE_HAND_WINDOW_SECONDS = float(os.environ.get('SHOTLAB_BALL_VALIDATE_HAND_WINDOW_SECONDS', '0.2'))
SHOTLAB_BALL_VALIDATE_MAX_HAND_DIST_PX = float(os.environ.get('SHOTLAB_BALL_VALIDATE_MAX_HAND_DIST_PX', '140'))
SHOTLAB_BALL_COVERAGE_MIN = float(os.environ.get('SHOTLAB_BALL_COVERAGE_MIN', '0.30'))
SHOTLAB_DEBUG_BALL = os.environ.get('SHOTLAB_DEBUG_BALL', '0') == '1'
SHOTLAB_DEBUG_CALIBRATION = os.environ.get('SHOTLAB_DEBUG_CALIBRATION', '0') == '1'
SHOTLAB_DEBUG_REJECTED_SHOTS = os.environ.get('SHOTLAB_DEBUG_REJECTED_SHOTS', '0') == '1'
SHOTLAB_DROP_JUMP_LOW = os.environ.get('SHOTLAB_DROP_JUMP_LOW', '0') == '1'
SHOTLAB_DROP_BALL_NOT_UPWARD = os.environ.get('SHOTLAB_DROP_BALL_NOT_UPWARD', '0') == '1'
SHOTLAB_FILTER_REBOUNDS = os.environ.get('SHOTLAB_FILTER_REBOUNDS', '1') != '0'
SHOTLAB_FILTER_DRIBBLES = os.environ.get('SHOTLAB_FILTER_DRIBBLES', '1') != '0'
SHOTLAB_REBOUND_CONFIDENCE_THRESHOLD = float(os.environ.get('SHOTLAB_REBOUND_CONFIDENCE_THRESHOLD', '0.6'))
SHOTLAB_DRIBBLE_CONFIDENCE_THRESHOLD = float(os.environ.get('SHOTLAB_DRIBBLE_CONFIDENCE_THRESHOLD', '0.6'))
SHOTLAB_TRAJECTORY_VALIDATION_THRESHOLD = float(os.environ.get('SHOTLAB_TRAJECTORY_VALIDATION_THRESHOLD', '0.5'))
SHOTLAB_NET_ZONE_PAD_X = float(os.environ.get('SHOTLAB_NET_ZONE_PAD_X', '0.2'))
SHOTLAB_NET_ZONE_PAD_Y = float(os.environ.get('SHOTLAB_NET_ZONE_PAD_Y', '0.1'))
SHOTLAB_NET_ZONE_PAD_MIN_PX = float(os.environ.get('SHOTLAB_NET_ZONE_PAD_MIN_PX', '4'))
SHOTLAB_USE_INTELLIGENT_OUTCOME = os.environ.get('SHOTLAB_USE_INTELLIGENT_OUTCOME', '1') != '0'
SHOTLAB_RIM_FALLBACK_WIDTH_RATIO = float(os.environ.get('SHOTLAB_RIM_FALLBACK_WIDTH_RATIO', '0.55'))
SHOTLAB_RIM_FALLBACK_HEIGHT_RATIO = float(os.environ.get('SHOTLAB_RIM_FALLBACK_HEIGHT_RATIO', '0.35'))
SHOTLAB_RIM_FALLBACK_Y_OFFSET_RATIO = float(os.environ.get('SHOTLAB_RIM_FALLBACK_Y_OFFSET_RATIO', '0.05'))
SHOTLAB_POSE_MIN_VISIBILITY = float(os.environ.get('POSE_LANDMARK_MIN_VISIBILITY', '0.3'))
SHOTLAB_POSE_STRIDE = int(os.environ.get('SHOTLAB_POSE_STRIDE', str(SHOTLAB_FRAME_STRIDE)))
SHOTLAB_DEBUG_POSE = os.environ.get('SHOTLAB_DEBUG_POSE', '0') == '1'
SHOTLAB_DEBUG_FORM_SCORE = os.environ.get('SHOTLAB_DEBUG_FORM_SCORE', '0') == '1'
SHOTLAB_INTERPOLATE_ANGLES = os.environ.get('SHOTLAB_INTERPOLATE_ANGLES', '0') == '1'
SHOTLAB_WRIST_FALLBACK_ANGLE = float(os.environ.get('SHOTLAB_WRIST_FALLBACK_ANGLE', '150.0'))
SHOTLAB_SHOT_DEDUPE_SECONDS = float(os.environ.get('SHOTLAB_SHOT_DEDUPE_SECONDS', '2.0'))
SHOTLAB_REQUIRE_PRE_SHOT = os.environ.get('SHOTLAB_REQUIRE_PRE_SHOT', '0') != '0'
SHOTLAB_CLIP_OVERLAY = os.environ.get('SHOTLAB_CLIP_OVERLAY', '1') != '0'
SHOTLAB_CLIP_TRAIL_FRAMES = int(os.environ.get('SHOTLAB_CLIP_TRAIL_FRAMES', '14'))
SHOTLAB_CALIBRATION_SAMPLES = int(os.environ.get('SHOTLAB_CALIBRATION_SAMPLES', '18'))
SHOTLAB_CALIBRATION_MIN_KEYPOINTS = int(os.environ.get('SHOTLAB_CALIBRATION_MIN_KEYPOINTS', '4'))
SHOTLAB_RIM_MIN_CONFIDENCE = float(os.environ.get('SHOTLAB_RIM_MIN_CONFIDENCE', str(Config.RIM_CONFIDENCE)))
SHOTLAB_ALLOW_FOLLOW_ONLY = os.environ.get('SHOTLAB_ALLOW_FOLLOW_ONLY', '0') != '0'
SHOTLAB_FOLLOW_ONLY_LOOKBACK_SECONDS = float(os.environ.get('SHOTLAB_FOLLOW_ONLY_LOOKBACK_SECONDS', '1.5'))
SHOTLAB_FOLLOW_SEGMENT_GAP_SECONDS = float(os.environ.get('SHOTLAB_FOLLOW_SEGMENT_GAP_SECONDS', '0.3'))
SHOTLAB_CLIP_BEFORE_SECONDS = float(os.environ.get('SHOTLAB_CLIP_BEFORE_SECONDS', '1.0'))
SHOTLAB_CLIP_AFTER_SECONDS = float(os.environ.get('SHOTLAB_CLIP_AFTER_SECONDS', '3.0'))
SHOTLAB_CLIP_MAX_DIM = int(os.environ.get('SHOTLAB_CLIP_MAX_DIM', '720'))
SHOTLAB_CLIP_PREGENERATE = os.environ.get('SHOTLAB_CLIP_PREGENERATE', '1') != '0'
SHOTLAB_USE_VELOCITY_CANDIDATES = os.environ.get('SHOTLAB_USE_VELOCITY_CANDIDATES', '1') != '0'
SHOTLAB_SHOT_DETECTION_MODE = os.environ.get('SHOTLAB_SHOT_DETECTION_MODE', 'state_machine')

SHOTLAB_DEFAULT_BENCHMARK = float(os.environ.get('SHOTLAB_DEFAULT_BENCHMARK', '125'))
SHOTLAB_DEFAULT_STD = float(os.environ.get('SHOTLAB_DEFAULT_STD', '15'))
SHOTLAB_BENCHMARKS_FILE = os.environ.get(
    'SHOTLAB_BENCHMARKS_FILE',
    str(Path(__file__).parent / 'shotlab_benchmarks.json')
)
SHOTLAB_ZONE_BENCHMARKS = {
    'restricted_area': float(os.environ.get('SHOTLAB_BENCHMARK_RESTRICTED', '125')),
    'paint': float(os.environ.get('SHOTLAB_BENCHMARK_PAINT', '125')),
    'mid_range': float(os.environ.get('SHOTLAB_BENCHMARK_MID', '125')),
    'left_corner_3': float(os.environ.get('SHOTLAB_BENCHMARK_LC3', '125')),
    'right_corner_3': float(os.environ.get('SHOTLAB_BENCHMARK_RC3', '125')),
    'left_wing_3': float(os.environ.get('SHOTLAB_BENCHMARK_LW3', '125')),
    'right_wing_3': float(os.environ.get('SHOTLAB_BENCHMARK_RW3', '125')),
    'top_of_key_3': float(os.environ.get('SHOTLAB_BENCHMARK_TOK3', '125')),
    'left_baseline_2': float(os.environ.get('SHOTLAB_BENCHMARK_LB2', '125')),
    'right_baseline_2': float(os.environ.get('SHOTLAB_BENCHMARK_RB2', '125')),
    'left_wing_2': float(os.environ.get('SHOTLAB_BENCHMARK_LW2', '125')),
    'right_wing_2': float(os.environ.get('SHOTLAB_BENCHMARK_RW2', '125')),
    'unknown': float(os.environ.get('SHOTLAB_BENCHMARK_UNKNOWN', '125'))
}

shotlab_models_initialized = False
shotlab_benchmark_cache = None
shotlab_status = {
    'stage': 'idle',
    'detail': '',
    'progress': 0.0,
    'updated_at': 0.0
}
shotlab_build_id = os.environ.get('SHOTLAB_BUILD_ID', f"shotlab_app_{int(time.time())}")
shotlab_sessions = {}

# ====================== DETECTION + STORAGE HELPERS ======================

class ShotLabDetectionModel:
    def __init__(self):
        self.model_type = None
        self.model = None
        self.model_label = None
        self.device = None
        self.model_path = None
        self._init_model()

    def _resolve_device(self):
        preferred = os.environ.get('SHOTLAB_DEVICE')
        if preferred:
            return preferred
        if not TORCH_AVAILABLE:
            return None
        if torch.cuda.is_available():
            return 'cuda'
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 'mps'
        return 'cpu'

    def _init_model(self):
        preferred = Config.BALL_MODEL_TYPE
        self.device = self._resolve_device()
        if preferred == 'custom' and self._init_custom():
            return
        if preferred in ('roboflow', 'auto'):
            if self._init_roboflow():
                return
        self._init_yolo()

    def _init_custom(self):
        if not Config.BASKETBALL_MODEL:
            return False
        model_path = Path(Config.BASKETBALL_MODEL)
        if not model_path.is_absolute():
            model_path = Path(__file__).parent.parent / model_path
        if not model_path.exists():
            return False
        try:
            self.model = YOLO(str(model_path))
            self.model_type = 'custom'
            self.model_label = f"custom:{model_path.name}"
            self.model_path = str(model_path)
            if self.device and TORCH_AVAILABLE:
                self.model.to(self.device)
            if self.device:
                print(f"ShotLab detector device: {self.device}")
            print(f"ShotLab detector: {self.model_label}")
            if hasattr(self.model, 'names'):
                print(f"ShotLab model classes: {self.model.names}")
            return True
        except Exception as exc:
            print(f"Warning: custom model init failed: {exc}")
            return False

    def _init_roboflow(self):
        if not ROBOFLOW_AVAILABLE or not Config.ROBOFLOW_API_KEY:
            return False
        try:
            rf = Roboflow(api_key=Config.ROBOFLOW_API_KEY)
            project = rf.workspace(Config.ROBOFLOW_WORKSPACE).project(Config.ROBOFLOW_PROJECT)
            self.model = project.version(Config.ROBOFLOW_VERSION).model
            self.model_type = 'roboflow'
            self.model_label = f"roboflow:{Config.ROBOFLOW_PROJECT}:{Config.ROBOFLOW_VERSION}"
            self.model_path = None
            if self.device:
                print(f"ShotLab detector device: {self.device}")
            print(f"ShotLab detector: {self.model_label}")
            return True
        except Exception as exc:
            print(f"Warning: Roboflow init failed, falling back to YOLO: {exc}")
            return False

    def _init_yolo(self):
        try:
            self.model = YOLO('yolo11m.pt')
            self.model_type = 'yolov11'
            self.model_label = 'yolo11m'
            self.model_path = 'yolo11m.pt'
            if self.device and TORCH_AVAILABLE:
                self.model.to(self.device)
            if self.device:
                print(f"ShotLab detector device: {self.device}")
            print("ShotLab detector: yolo11m")
            return True
        except Exception as exc:
            print(f"Warning: YOLOv11 init failed: {exc}")
        try:
            fallback_path = Path(__file__).parent.parent / 'yolov8s.pt'
            self.model = YOLO(str(fallback_path) if fallback_path.exists() else 'yolov8s.pt')
            self.model_type = 'yolov8'
            self.model_label = 'yolov8s'
            self.model_path = str(fallback_path) if fallback_path.exists() else 'yolov8s.pt'
            if self.device and TORCH_AVAILABLE:
                self.model.to(self.device)
            if self.device:
                print(f"ShotLab detector device: {self.device}")
            print("ShotLab detector: yolov8s")
            return True
        except Exception as exc:
            print(f"Warning: YOLOv8 init failed: {exc}")
        self.model = None
        self.model_type = None
        self.model_label = None
        return False

    def detect_ball(self, frame):
        if self.model is None:
            return sv.Detections.empty()
        if self.model_type == 'roboflow':
            return self._detect_ball_roboflow(frame)
        return self._detect_ball_yolo(frame)

    def detect_rim(self, frame):
        if self.model is None:
            return None
        if self.model_type == 'roboflow':
            return self._detect_rim_roboflow(frame)
        return self._detect_rim_yolo(frame)

    def _detect_ball_roboflow(self, frame):
        try:
            result = self.model.predict(
                frame,
                confidence=Config.ROBOFLOW_CONFIDENCE,
                overlap=Config.ROBOFLOW_OVERLAP
            )
            predictions = result.predictions if result else []
        except Exception as exc:
            print(f"ShotLab Roboflow ball detection error: {exc}")
            return sv.Detections.empty()

        boxes = []
        confidences = []
        for pred in predictions:
            class_name = str(getattr(pred, 'class_name', '')).lower()
            if class_name not in Config.ROBOFLOW_BALL_CLASSES:
                continue
            x = float(pred.x)
            y = float(pred.y)
            w = float(pred.width)
            h = float(pred.height)
            boxes.append([x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0])
            confidences.append(float(getattr(pred, 'confidence', 0.0)))

        detections = _detections_from_boxes(boxes, confidences)
        return _filter_ball_detections(detections)

    def _detect_ball_yolo(self, frame):
        class_ids = Config.BALL_CLASS_IDS if Config.BALL_CLASS_IDS else None
        if self.model_type == 'custom' and os.getenv('SHOTLAB_FORCE_CLASS_IDS', '0') != '1':
            class_ids = None
        try:
            results = self.model.predict(
                frame,
                imgsz=Config.BALL_IMG_SIZE,
                conf=Config.BALL_CONFIDENCE,
                iou=Config.BALL_IOU,
                classes=class_ids,
                device=self.device,
                verbose=False
            )
        except Exception as exc:
            print(f"ShotLab model prediction failed: {exc}")
            return sv.Detections.empty()
        detections = sv.Detections.from_ultralytics(results[0]) if results else sv.Detections.empty()
        if SHOTLAB_DEBUG_BALL:
            if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                self._no_detection_count = getattr(self, '_no_detection_count', 0) + 1
                if self._no_detection_count % 50 == 0:
                    print(f"⚠️  Still no detections after {self._no_detection_count} frames")
        return _filter_ball_detections(detections)

    def _detect_rim_roboflow(self, frame):
        try:
            result = self.model.predict(
                frame,
                confidence=Config.ROBOFLOW_CONFIDENCE,
                overlap=Config.ROBOFLOW_OVERLAP
            )
            predictions = result.predictions if result else []
        except Exception as exc:
            print(f"ShotLab Roboflow rim detection error: {exc}")
            return None

        rim_candidates = []
        for pred in predictions:
            class_name = str(getattr(pred, 'class_name', '')).lower()
            if class_name not in Config.ROBOFLOW_RIM_CLASSES:
                continue
            rim_candidates.append(pred)

        if not rim_candidates:
            return None
        best = max(rim_candidates, key=lambda p: float(getattr(p, 'confidence', 0.0)))
        return {
            'x': float(best.x),
            'y': float(best.y),
            'width': float(best.width),
            'height': float(best.height),
            'confidence': float(getattr(best, 'confidence', 0.0)),
            'source': 'roboflow'
        }

    def _detect_rim_yolo(self, frame):
        if not Config.RIM_CLASS_IDS:
            return None
        results = self.model.predict(
            frame,
            imgsz=Config.BALL_IMG_SIZE,
            conf=SHOTLAB_RIM_CONFIDENCE,
            iou=Config.BALL_IOU,
            classes=Config.RIM_CLASS_IDS,
            device=self.device,
            verbose=False
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confidences = results[0].boxes.conf.cpu().numpy()
        idx = int(np.argmax(confidences))
        x1, y1, x2, y2 = boxes[idx]
        return {
            'x': float((x1 + x2) / 2.0),
            'y': float((y1 + y2) / 2.0),
            'width': float(x2 - x1),
            'height': float(y2 - y1),
            'confidence': float(confidences[idx]),
            'source': self.model_type
        }


def _detections_from_boxes(boxes, confidences):
    if not boxes:
        return sv.Detections.empty()
    return sv.Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        confidence=np.array(confidences, dtype=np.float32),
        class_id=np.zeros(len(boxes), dtype=int)
    )


def _filter_ball_detections(detections):
    if detections is None or len(detections) == 0:
        return sv.Detections.empty()
    valid_indices = []
    for i in range(len(detections)):
        x1, y1, x2, y2 = detections.xyxy[i]
        width = x2 - x1
        height = y2 - y1
        if width <= 0 or height <= 0:
            continue
        if width < Config.BALL_MIN_SIZE or height < Config.BALL_MIN_SIZE:
            continue
        if width > Config.BALL_MAX_SIZE or height > Config.BALL_MAX_SIZE:
            continue
        aspect_ratio = width / height if height > 0 else 0.0
        if aspect_ratio < Config.BALL_ASPECT_MIN or aspect_ratio > Config.BALL_ASPECT_MAX:
            continue
        valid_indices.append(i)
    if not valid_indices:
        if SHOTLAB_DEBUG_BALL:
            print(f"⚠️  All {len(detections)} detections filtered out by size/aspect constraints.")
        return sv.Detections.empty()
    return detections[valid_indices]


def get_detection_model():
    global shotlab_detector
    if shotlab_detector is None:
        shotlab_detector = ShotLabDetectionModel()
    return shotlab_detector


def get_training_storage():
    global training_storage
    if not Config.COLLECT_TRAINING_DATA:
        return None
    if training_storage is None:
        try:
            training_storage = ShotLabS3Storage(
                bucket_name=Config.S3_TRAINING_BUCKET,
                aws_access_key=Config.AWS_ACCESS_KEY_ID,
                aws_secret_key=Config.AWS_SECRET_ACCESS_KEY,
                region=Config.AWS_REGION
            )
        except Exception as exc:
            print(f"Warning: Could not initialize training storage: {exc}")
            training_storage = None
    return training_storage


def get_face_cascade():
    global face_cascade
    if face_cascade is not None:
        return face_cascade
    try:
        cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        if os.path.exists(cascade_path):
            face_cascade = cv2.CascadeClassifier(cascade_path)
        else:
            face_cascade = None
    except Exception:
        face_cascade = None
    return face_cascade


def blur_faces(frame):
    if not Config.BLUR_FACES:
        return frame
    cascade = get_face_cascade()
    if cascade is None:
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if faces is None or len(faces) == 0:
        return frame
    blurred = frame.copy()
    strength = max(3, int(Config.BLUR_FACES_STRENGTH))
    if strength % 2 == 0:
        strength += 1
    for (x, y, w, h) in faces:
        roi = blurred[y:y + h, x:x + w]
        if roi.size == 0:
            continue
        blurred[y:y + h, x:x + w] = cv2.GaussianBlur(roi, (strength, strength), 0)
    return blurred


class TrainingDataCollector:
    def __init__(self, session_id, video_metadata=None):
        self.session_id = session_id
        self.video_metadata = video_metadata or {}
        self.frame_save_counter = 0
        self.storage = get_training_storage()
        self.is_duplicate = False
        self.video_hash = None

    def should_save_frame(self, frame_idx, detections, metadata):
        if not self.storage or not Config.COLLECT_TRAINING_DATA:
            return False
        if self.is_duplicate:
            return False
        self.frame_save_counter += 1
        if Config.FRAME_SAVE_FREQUENCY > 0 and self.frame_save_counter % Config.FRAME_SAVE_FREQUENCY == 0:
            return True
        if metadata and metadata.get('shot_detected_by_pose') and (detections is None or len(detections) == 0):
            return True
        if detections is not None and len(detections) > 0:
            confs = detections.confidence if hasattr(detections, 'confidence') else None
            max_conf = float(np.max(confs)) if confs is not None and len(confs) > 0 else 0.0
            if Config.LOW_CONF_MIN < max_conf < Config.LOW_CONF_MAX:
                return True
        if metadata and metadata.get('is_release_point'):
            return True
        return False

    def save_frame_async(self, frame, detections, metadata, frame_idx):
        if not self.storage:
            return
        if self.is_duplicate:
            return
        payload = metadata.copy() if metadata else {}
        payload.update(self.video_metadata)
        if self.video_hash:
            payload['video_hash'] = self.video_hash
        frame_to_save = blur_faces(frame) if Config.BLUR_FACES else frame
        try:
            training_executor.submit(
                self.storage.save_training_frame,
                frame_to_save,
                detections,
                payload,
                self.session_id,
                frame_idx
            )
        except Exception as exc:
            print(f"Warning: Training data submit failed: {exc}")

# ====================== POSE & ANGLE UTILS ======================

def _shotlab_session_dir():
    return os.path.join(app.config['UPLOAD_FOLDER'], 'shotlab_sessions')

def _shotlab_session_path(session_id):
    return os.path.join(_shotlab_session_dir(), f'{session_id}.json')

def _save_shotlab_session(session_id, data):
    try:
        os.makedirs(_shotlab_session_dir(), exist_ok=True)
        payload = {
            'video_path': data.get('video_path'),
            'fps': data.get('fps'),
            'shots': data.get('shots'),
            'total_frames': data.get('total_frames'),
            'rim_position': data.get('rim_position'),
            'net_zone': data.get('net_zone'),
            'ball_tracks': data.get('ball_tracks')
        }
        with open(_shotlab_session_path(session_id), 'w') as handle:
            json.dump(payload, handle)
    except Exception as e:
        print(f"ShotLab session persist failed: {e}")

def _load_shotlab_session(session_id):
    try:
        path = _shotlab_session_path(session_id)
        if not os.path.exists(path):
            return None
        with open(path, 'r') as handle:
            data = json.load(handle)
        data['ball_tracks_by_frame'] = None
        data['created_at'] = time.time()
        return data
    except Exception as e:
        print(f"ShotLab session load failed: {e}")
        return None

def build_video_signature(video_path, original_name=None):
    """Lightweight signature to associate calibration with an upload."""
    try:
        size = os.path.getsize(video_path)
    except OSError:
        size = 0
    base_name = original_name or os.path.basename(video_path)
    return f"{base_name}:{size}"

def get_3d_point(landmarks, index, width, height, min_visibility=None):
    """Extract (x, y, z) from Mediapipe landmarks. Returns None if not visible enough."""
    if min_visibility is None:
        min_visibility = SHOTLAB_POSE_MIN_VISIBILITY
    if index >= len(landmarks) or landmarks[index].visibility < min_visibility:
        return None
    return np.array([
        landmarks[index].x * width,
        landmarks[index].y * height,
        landmarks[index].z
    ])

def calculate_3d_angle(a, b, c):
    """Compute angle at b formed by points a->b->c in 3D."""
    if a is None or b is None or c is None:
        return None
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-5:
        return None
    cosine_angle = np.dot(ba, bc) / denom
    return np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

def get_arm_state(landmarks, width, height):
    """
    'pre_shot' => wrists close together below shoulders
    'follow_through' => wrist above shoulder
    'neutral' => default
    """
    def get_point(index, min_vis=0.35):
        if index >= len(landmarks) or landmarks[index].visibility < min_vis:
            return None
        return np.array([
            landmarks[index].x * width,
            landmarks[index].y * height,
            landmarks[index].z
        ])

    right_shoulder = get_point(12)
    right_elbow    = get_point(14)
    right_wrist    = get_point(16)
    left_shoulder  = get_point(11)
    left_elbow     = get_point(13)
    left_wrist     = get_point(15)
    left_hip       = get_point(23)
    right_hip      = get_point(24)

    if (right_wrist is not None and left_wrist is not None and
        left_hip is not None and right_hip is not None and
        (right_shoulder is not None or left_shoulder is not None)):
        waist_y = (left_hip[1] + right_hip[1]) / 2.0
        avg_wrist_y = (right_wrist[1] + left_wrist[1]) / 2.0
        dist_wrists = np.linalg.norm(right_wrist - left_wrist)
        shoulder_y = None
        if right_shoulder is not None and left_shoulder is not None:
            shoulder_y = min(right_shoulder[1], left_shoulder[1])
        elif right_shoulder is not None:
            shoulder_y = right_shoulder[1]
        elif left_shoulder is not None:
            shoulder_y = left_shoulder[1]
        if shoulder_y is not None and (dist_wrists < 0.14 * width and avg_wrist_y < waist_y
            and avg_wrist_y > shoulder_y + 0.03 * height):
            return "pre_shot"

    if right_wrist is not None and right_shoulder is not None:
        if right_shoulder[1] - right_wrist[1] > 0.05 * height:
            return "follow_through"
    if left_wrist is not None and left_shoulder is not None:
        if left_shoulder[1] - left_wrist[1] > 0.05 * height:
            return "follow_through"

    if right_shoulder is not None and right_wrist is not None:
        if right_wrist[1] > right_shoulder[1]:
            return "neutral"
    if left_shoulder is not None and left_wrist is not None:
        if left_wrist[1] > left_shoulder[1]:
            return "neutral"

    return "neutral"

# ====================== PROCESS VIDEO FRAMES ======================

def process_video_frames(frames_data):
    """
    Process video frames from base64 encoded images.
    Returns: shot_angles, landmark_frames
    """
    if not MEDIAPIPE_AVAILABLE:
        return [], []
    
    shot_angles = []
    landmark_frames = []
    
    previous_stage = "neutral"
    start_time = None
    last_print_time = time.time()
    recording_active = False
    seen_follow_through = False
    
    for frame_data in frames_data:
        # Decode base64 image
        frame_bytes = base64.b64decode(frame_data['image'].split(',')[1])
        nparr = np.frombuffer(frame_bytes, dtype=np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            continue
            
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)
        
        h, w, _ = frame.shape
        current_time = frame_data.get('timestamp', time.time())
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            state = get_arm_state(landmarks, w, h)
            
            # Compute angles
            right_shoulder = get_3d_point(landmarks, 12, w, h)
            right_elbow    = get_3d_point(landmarks, 14, w, h)
            right_wrist    = get_3d_point(landmarks, 16, w, h)
            
            elbow_angle = calculate_3d_angle(right_shoulder, right_elbow, right_wrist)
            wrist_angle = calculate_3d_angle(right_elbow, right_wrist,
                                             get_3d_point(landmarks, 20, w, h))
            arm_angle   = calculate_3d_angle(get_3d_point(landmarks, 11, w, h),
                                             right_shoulder, right_elbow)
            
            # Store full body landmarks
            frame_landmarks_3d = np.full((33,3), np.nan, dtype=np.float32)
            for i in range(33):
                p = get_3d_point(landmarks, i, w, h)
                if p is not None:
                    frame_landmarks_3d[i] = p
            
            # Stage transitions
            if state != previous_stage:
                if state == "pre_shot" and not recording_active:
                    recording_active = True
                    seen_follow_through = False
                    start_time = current_time
                    shot_angles = []
                    landmark_frames = []
                    last_print_time = start_time
                elif state == "neutral" and recording_active and not seen_follow_through:
                    recording_active = False
                    seen_follow_through = False
                    start_time = None
                    shot_angles = []
                    landmark_frames = []
                elif state == "follow_through" and recording_active:
                    seen_follow_through = True
                elif state == "pre_shot" and recording_active and seen_follow_through:
                    elapsed = current_time - start_time
                    landmark_frames.append({
                        'time': float(elapsed),
                        'landmarks': frame_landmarks_3d.tolist()
                    })
                    break  # Shot completed
                
                previous_stage = state
            
            # Record frames while actively recording
            if recording_active:
                elapsed = current_time - start_time if start_time else 0.0
                landmark_frames.append({
                    'time': float(elapsed),
                    'landmarks': frame_landmarks_3d.tolist()
                })
                
                if state in ["pre_shot", "follow_through"]:
                    if current_time - last_print_time >= 0.1:
                        shot_angles.append({
                            'state': state,
                            'time': float(elapsed),
                            'elbow_angle': float(elbow_angle) if elbow_angle else None,
                            'wrist_angle': float(wrist_angle) if wrist_angle else None,
                            'arm_angle': float(arm_angle) if arm_angle else None
                        })
                        last_print_time = current_time
    
    return shot_angles, landmark_frames

# ====================== FORM ANALYSIS ======================

def compute_overall_form(e, w, a):
    angles = []
    if e is not None:
        angles.append(e)
    if w is not None:
        angles.append(w)
    if a is not None:
        angles.append(a)
    if len(angles) == 0:
        return None
    return sum(angles) / len(angles)

def extract_form_series(shot_data):
    times = []
    form_vals = []
    for entry in shot_data:
        t = entry['time']
        e = entry.get('elbow_angle')
        w = entry.get('wrist_angle')
        a = entry.get('arm_angle')
        measure = compute_overall_form(e, w, a)
        if measure is not None:
            times.append(t)
            form_vals.append(measure)
    return np.array(times), np.array(form_vals)

def compute_user_closeness(bench_form, user_form, path):
    alpha = 2.0
    user_map = {}
    for (i, j) in path:
        user_map.setdefault(j, []).append(i)
    
    user_closeness = np.zeros_like(user_form)
    for j in range(len(user_form)):
        if j in user_map:
            i_list = user_map[j]
            i_mid = i_list[len(i_list)//2]
            diff = abs(float(user_form[j]) - float(bench_form[i_mid]))
            score = max(0.0, min(100.0, 100.0 - alpha * diff))
        else:
            score = 100.0
        user_closeness[j] = score
    return user_closeness

def generate_feedback(benchmark_data, user_data, bench_times, user_times, user_closeness):
    """Generate actionable feedback comparing user shot to benchmark."""
    feedback = []
    
    avg_closeness = np.mean(user_closeness) if len(user_closeness) > 0 else 0
    feedback.append(f"Overall Score: {avg_closeness:.1f}%")
    
    if avg_closeness >= 90:
        feedback.append("Excellent form! Your shot closely matches the benchmark.")
    elif avg_closeness >= 75:
        feedback.append("Good form with room for improvement.")
    elif avg_closeness >= 60:
        feedback.append("Your form needs work. Focus on key areas below.")
    else:
        feedback.append("Significant differences detected. Review the specific feedback below.")
    
    return feedback

# ====================== SHOTLAB HELPERS ======================

def detect_basketball_local(frame):
    """
    Detect basketball in frame using local YOLOv8
    Returns: supervision Detections object
    """
    detector = get_detection_model()
    return detector.detect_ball(frame)

def debug_ball_detection_frame(frame, frame_idx, detector):
    print(f"\n=== BALL DETECTION DEBUG (Frame {frame_idx}) ===")
    print(f"Model path: {detector.model_path or 'N/A'}")
    print(f"Model loaded: {detector.model is not None}")
    print(f"Model type: {detector.model_type}")
    print(f"Model device: {detector.device}")
    if detector.model is None or detector.model_type == 'roboflow':
        print("Skipping raw YOLO debug (model not available or Roboflow).")
        return

    try:
        results = detector.model.predict(
            frame,
            imgsz=Config.BALL_IMG_SIZE,
            conf=0.01,
            iou=Config.BALL_IOU,
            classes=None,
            device=detector.device,
            verbose=True
        )
        raw_boxes = results[0].boxes if results else None
        raw_count = len(raw_boxes) if raw_boxes is not None else 0
        print(f"Raw detections: {raw_count}")
        if hasattr(detector.model, 'names'):
            print(f"Model classes: {detector.model.names}")

        if raw_boxes is not None and raw_count > 0:
            for i, box in enumerate(raw_boxes[:5]):
                cls_id = int(box.cls)
                cls_name = detector.model.names.get(cls_id, 'unknown') if hasattr(detector.model, 'names') else 'unknown'
                conf = float(box.conf)
                bbox = box.xyxy[0].tolist()
                print(f"  Detection {i}: class={cls_id} ({cls_name}), conf={conf:.3f}, bbox={bbox}")
        else:
            print("  ❌ NO DETECTIONS FOUND")
            print(f"  Frame shape: {frame.shape}")
            print(f"  Frame dtype: {frame.dtype}")
            print(f"  Frame range: [{frame.min()}, {frame.max()}]")
            debug_path = '/tmp/shotlab_debug_frame.jpg'
            cv2.imwrite(debug_path, frame)
            print(f"  Saved frame to {debug_path} for inspection")
    except Exception as exc:
        print(f"  ❌ DETECTION FAILED: {exc}")

def initialize_shotlab_models():
    """Initialize local models and tracking utilities for ShotLab."""
    global shotlab_models_initialized
    if shotlab_models_initialized:
        return True, None
    detector = get_detection_model()
    if detector.model is None:
        return False, 'No ball detection model available'
    shotlab_models_initialized = True
    return True, None

def detect_court_keypoints(frame):
    """Court detection - manual calibration only."""
    return []

def encode_frame_base64(frame):
    if frame is None:
        return None
    ok, buffer = cv2.imencode('.jpg', frame)
    if not ok:
        return None
    return base64.b64encode(buffer).decode('utf-8')

def sample_video_frames(video_path, num_samples):
    """Sample frames uniformly across a video."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        cap.release()
        return [], total_frames
    count = max(1, min(num_samples, total_frames))
    indices = np.linspace(0, total_frames - 1, count, dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append((int(idx), frame.copy()))
    cap.release()
    return frames, total_frames

def _find_keypoint_by_class(keypoints, class_names):
    for name in class_names:
        for kp in keypoints:
            if kp.get('class') == name:
                return kp
    return None

def _extract_court_corners(keypoints):
    """Extract baseline/opposite baseline corners in a stable order."""
    if not keypoints or len(keypoints) < 4:
        return None

    class_candidates = {
        'baseline_left': ['baseline_left', 'baseline-left', 'left_baseline', 'baseline_l', 'left_baseline_corner'],
        'baseline_right': ['baseline_right', 'baseline-right', 'right_baseline', 'baseline_r', 'right_baseline_corner'],
        'opposite_baseline_left': ['opposite_baseline_left', 'far_baseline_left', 'top_baseline_left', 'opposite-left'],
        'opposite_baseline_right': ['opposite_baseline_right', 'far_baseline_right', 'top_baseline_right', 'opposite-right']
    }

    bl = _find_keypoint_by_class(keypoints, class_candidates['baseline_left'])
    br = _find_keypoint_by_class(keypoints, class_candidates['baseline_right'])
    obl = _find_keypoint_by_class(keypoints, class_candidates['opposite_baseline_left'])
    obr = _find_keypoint_by_class(keypoints, class_candidates['opposite_baseline_right'])

    if bl and br and obl and obr:
        return np.float32([
            [bl['x'], bl['y']],
            [br['x'], br['y']],
            [obl['x'], obl['y']],
            [obr['x'], obr['y']]
        ])

    # Fallback: infer corners by y (baseline is typically closer to camera)
    pts = np.array([[kp['x'], kp['y']] for kp in keypoints], dtype=np.float32)
    if len(pts) < 4:
        return None
    order_y = np.argsort(pts[:, 1])
    top_two = pts[order_y[:2]]
    bottom_two = pts[order_y[-2:]]
    top_two = top_two[np.argsort(top_two[:, 0])]
    bottom_two = bottom_two[np.argsort(bottom_two[:, 0])]
    return np.float32([
        [bottom_two[0][0], bottom_two[0][1]],
        [bottom_two[1][0], bottom_two[1][1]],
        [top_two[0][0], top_two[0][1]],
        [top_two[1][0], top_two[1][1]]
    ])

def get_perspective_transform(keypoints):
    """Compute perspective transform matrix from detected keypoints."""
    detected_points = _extract_court_corners(keypoints)
    if detected_points is None:
        return None
    court_points_real = np.float32([
        [0, 0],
        [50, 0],
        [0, 47],
        [50, 47]
    ])
    return cv2.getPerspectiveTransform(detected_points, court_points_real)

def detect_court_transform_multi(video_path, num_samples=SHOTLAB_CALIBRATION_SAMPLES):
    """Detect court keypoints across multiple frames and pick the best transform."""
    frames, total_frames = sample_video_frames(video_path, num_samples)
    best = None
    for frame_idx, frame in frames:
        keypoints = detect_court_keypoints(frame)
        transform = get_perspective_transform(keypoints)
        score = len(keypoints) + (10 if transform is not None else 0)
        if best is None or score > best['score']:
            best = {
                'frame_idx': frame_idx,
                'frame': frame,
                'keypoints': keypoints,
                'transform': transform,
                'score': score
            }
    if best is None:
        return None, [], None, {
            'samples': 0,
            'total_frames': total_frames,
            'best_keypoints': 0,
            'transform_available': False
        }
        return None, [], None, debug, None
    preview = encode_frame_base64(best['frame'])
    debug = {
        'samples': len(frames),
        'total_frames': total_frames,
        'best_frame': best['frame_idx'],
        'best_keypoints': len(best['keypoints']),
        'transform_available': best['transform'] is not None,
        'best_shape': list(best['frame'].shape[:2])
    }
    return best['transform'], best['keypoints'], preview, debug, best['frame'].shape

def manual_court_transform_from_request(form, frame_shape):
    """Compute a court transform from manual corner clicks (normalized coords)."""
    if frame_shape is None:
        return None
    try:
        points_json = form.get('court_points')
        if not points_json:
            return None
        points = json.loads(points_json)
        if not isinstance(points, list) or len(points) < 4:
            return None
        h, w = frame_shape[:2]
        detected_points = []
        for pt in points[:4]:
            x_norm = float(pt.get('x_norm'))
            y_norm = float(pt.get('y_norm'))
            detected_points.append([x_norm * w, y_norm * h])
        detected_points = np.float32(detected_points)
        court_points_real = np.float32([
            [0, 0],
            [50, 0],
            [0, 47],
            [50, 47]
        ])
        return cv2.getPerspectiveTransform(detected_points, court_points_real)
    except Exception:
        return None

def manual_court_transform_from_points(points, frame_shape):
    """Compute a court transform from normalized point list."""
    if frame_shape is None or not points or len(points) < 4:
        return None
    try:
        h, w = frame_shape[:2]
        detected_points = []
        for pt in points[:4]:
            x_norm = float(pt.get('x_norm'))
            y_norm = float(pt.get('y_norm'))
            detected_points.append([x_norm * w, y_norm * h])
        detected_points = np.float32(detected_points)
        court_points_real = np.float32([
            [0, 0],
            [50, 0],
            [0, 47],
            [50, 47]
        ])
        return cv2.getPerspectiveTransform(detected_points, court_points_real)
    except Exception:
        return None

def denormalize_landmarks(landmarks_norm, frame_shape):
    if not landmarks_norm or frame_shape is None:
        return None
    try:
        h, w = frame_shape[:2]
        landmarks_px = {}
        for name, payload in landmarks_norm.items():
            if not isinstance(payload, dict):
                continue
            x_norm = float(payload.get('x_norm'))
            y_norm = float(payload.get('y_norm'))
            landmarks_px[name] = (x_norm * w, y_norm * h)
        return landmarks_px if landmarks_px else None
    except Exception:
        return None

def manual_court_transform_from_landmarks(landmarks_norm, frame_shape):
    landmarks_px = denormalize_landmarks(landmarks_norm, frame_shape)
    if not landmarks_px:
        return None, None
    try:
        calibrator = CourtCalibrator()
        for name, pos in landmarks_px.items():
            calibrator.add_landmark(name, pos)
        if not calibrator.is_ready():
            return None, None
        result = calibrator.calibrate()
        meta = {
            'type': 'landmarks',
            'scale': result.get('scale'),
            'orientation': result.get('orientation'),
            'landmarks': landmarks_px
        }
        return result.get('homography'), meta
    except Exception:
        return None, None

def player_to_court_position(player_xy, transform_matrix, transform_meta=None):
    if player_xy is None or transform_matrix is None:
        return None
    point = np.array([[[player_xy[0], player_xy[1]]]], dtype=np.float32)
    court_pos = cv2.perspectiveTransform(point, transform_matrix)[0][0]
    if transform_meta and transform_meta.get('type') == 'landmarks':
        # Convert from basket-origin feet to legacy 50x47 court coords.
        court_pos = np.array([25.0 + court_pos[0], 47.0 - court_pos[1]], dtype=np.float32)
    return court_pos

def classify_shot_zone(court_x, court_y):
    """Classify shot into standard basketball zones (NBA half court)."""
    basket_x, basket_y = 25, 47
    distance = np.sqrt((court_x - basket_x) ** 2 + (court_y - basket_y) ** 2)
    is_three_pointer = distance > 23.75

    if distance < 5:
        return 'restricted_area'
    if court_x < 15:
        return 'left_corner_3' if is_three_pointer else 'left_baseline_2'
    if court_x > 35:
        return 'right_corner_3' if is_three_pointer else 'right_baseline_2'
    if 15 <= court_x <= 20:
        return 'left_wing_3' if is_three_pointer else 'left_wing_2'
    if 30 <= court_x <= 35:
        return 'right_wing_3' if is_three_pointer else 'right_wing_2'
    if is_three_pointer:
        return 'top_of_key_3'
    if distance > 15:
        return 'mid_range'
    return 'paint'

def load_shotlab_benchmarks():
    global shotlab_benchmark_cache
    if shotlab_benchmark_cache is not None:
        return shotlab_benchmark_cache
    try:
        if SHOTLAB_BENCHMARKS_FILE and os.path.exists(SHOTLAB_BENCHMARKS_FILE):
            with open(SHOTLAB_BENCHMARKS_FILE, 'r') as f:
                shotlab_benchmark_cache = json.load(f)
                return shotlab_benchmark_cache
    except Exception as e:
        print(f"ShotLab benchmark load error: {e}")
    shotlab_benchmark_cache = None
    return None

def get_zone_benchmark(zone):
    data = load_shotlab_benchmarks()
    if data and isinstance(data, dict):
        default = data.get('default', {})
        zones = data.get('zones', {})
        if zone in zones:
            entry = zones.get(zone, {})
            return float(entry.get('mean', SHOTLAB_DEFAULT_BENCHMARK)), float(entry.get('std', SHOTLAB_DEFAULT_STD))
        if 'unknown' in zones:
            entry = zones.get('unknown', {})
            return float(entry.get('mean', SHOTLAB_DEFAULT_BENCHMARK)), float(entry.get('std', SHOTLAB_DEFAULT_STD))
        if default:
            return float(default.get('mean', SHOTLAB_DEFAULT_BENCHMARK)), float(default.get('std', SHOTLAB_DEFAULT_STD))
    mean = SHOTLAB_ZONE_BENCHMARKS.get(zone, SHOTLAB_DEFAULT_BENCHMARK)
    return float(mean), SHOTLAB_DEFAULT_STD

def compute_shotsync_score(form_score, benchmark_mean, benchmark_std):
    """Convert form score (angle-based) into 0-100 similarity vs benchmark."""
    if form_score is None or benchmark_mean is None:
        return None
    std = benchmark_std if benchmark_std and benchmark_std > 0 else SHOTLAB_DEFAULT_STD
    diff = abs(float(form_score) - float(benchmark_mean))
    z = diff / std
    score = max(0.0, min(100.0, 100.0 - z * 20.0))
    return score

def get_form_score_for_shot(pose_frames, release_frame, start_frame, end_frame, search_gap_frames):
    """Get a stable form score near release; fallback to median in-shot."""
    if SHOTLAB_DEBUG_FORM_SCORE:
        count = getattr(get_form_score_for_shot, '_debug_count', 0) + 1
        get_form_score_for_shot._debug_count = count
        if count <= 5:
            frames_in_window = [
                e for e in pose_frames
                if start_frame <= int(e.get('frame_idx', 0)) <= end_frame
            ]
            frames_with_angles = [e for e in frames_in_window if e.get('angles') is not None]
            frames_with_scores = [
                e for e in frames_with_angles
                if e['angles'].get('form_score') is not None
            ]
            print(f"\n=== FORM SCORE RETRIEVAL (Shot {release_frame}) ===")
            print(f"Shot window: frames {start_frame}-{end_frame} ({end_frame - start_frame} frames)")
            print(f"Pose frames in window: {len(frames_in_window)}")
            print(f"Frames with angles: {len(frames_with_angles)} ({len(frames_with_angles)/max(1,len(frames_in_window))*100:.1f}%)")
            print(f"Frames with form_score: {len(frames_with_scores)} ({len(frames_with_scores)/max(1,len(frames_in_window))*100:.1f}%)")

    pose_entry = get_pose_entry_with_angles(pose_frames, release_frame, search_gap_frames)
    if pose_entry is None:
        pose_entry = get_nearest_pose_entry(pose_frames, release_frame)
    if pose_entry and pose_entry.get('angles'):
        form_score = pose_entry['angles'].get('form_score')
        if form_score is not None:
            if SHOTLAB_DEBUG_FORM_SCORE and get_form_score_for_shot._debug_count <= 5:
                print(f"✅ Form score from release frame: {form_score:.1f}")
            return float(form_score)

    candidates = [
        e['angles']['form_score']
        for e in pose_frames
        if e.get('angles')
        and e['angles'].get('form_score') is not None
        and start_frame <= int(e.get('frame_idx', 0)) <= end_frame
    ]
    if candidates:
        return float(np.median(np.array(candidates, dtype=np.float32)))
    if SHOTLAB_DEBUG_FORM_SCORE and get_form_score_for_shot._debug_count <= 5:
        print("❌ No form score found for shot")
    return None

def filter_non_jump_shots(
    shot_attempts,
    pose_frames,
    ball_tracks,
    fps,
    rim_zone=None,
    net_zone=None,
    frame_height=None,
    camera_position=None,
    debug=None
):
    """Filter shots using trajectory validation instead of jump/ball-upward checks."""
    if debug is None:
        debug = {}

    debug.setdefault('dropped_reasons', defaultdict(int))
    debug['input'] = len(shot_attempts)
    debug['trajectory_filter'] = {
        'input_count': len(shot_attempts),
        'valid_shots': 0,
        'invalid_shots': 0,
        'details': []
    }
    debug['dropped_shots'] = []

    if not shot_attempts:
        debug['kept'] = 0
        debug['dropped'] = 0
        debug['dropped_reasons'] = dict(debug['dropped_reasons'])
        return shot_attempts, debug

    ball_ordered, ball_frames = build_ball_track_index(ball_tracks) if ball_tracks else ([], [])
    filtered = []

    for shot in shot_attempts:
        start_frame = int(shot.get('start_frame', shot.get('release_frame', 0)))
        end_frame = int(shot.get('end_frame', shot.get('release_frame', start_frame)))
        release_frame = int(shot.get('release_frame', start_frame))

        shot_tracks = get_tracks_in_window(ball_ordered, ball_frames, start_frame, end_frame)
        validation = validate_shot_trajectory(
            ball_tracks=shot_tracks,
            rim_zone=rim_zone,
            net_zone=net_zone,
            camera_position=camera_position
        )

        debug['trajectory_filter']['details'].append({
            'release_frame': release_frame,
            'is_valid': validation['is_valid_shot'],
            'confidence': validation['confidence'],
            'reason': validation['reason'],
            'signals': validation.get('signals', {})
        })

        if validation['is_valid_shot']:
            debug['trajectory_filter']['valid_shots'] += 1
            filtered.append(shot)
        else:
            debug['trajectory_filter']['invalid_shots'] += 1
            debug['dropped_reasons']['trajectory_invalid'] += 1
            debug['dropped_shots'].append({
                'release_frame': release_frame,
                'reason': validation['reason']
            })

    debug['kept'] = len(filtered)
    debug['dropped'] = max(0, len(shot_attempts) - len(filtered))
    debug['dropped_reasons'] = dict(debug['dropped_reasons'])
    return filtered, debug


def _normalize_zone_box(zone):
    if not zone:
        return None
    if 'x1' in zone and 'x2' in zone:
        x1 = float(zone.get('x1', 0))
        y1 = float(zone.get('y1', 0))
        x2 = float(zone.get('x2', 0))
        y2 = float(zone.get('y2', 0))
    elif 'x' in zone and 'width' in zone:
        x1 = float(zone.get('x', 0))
        y1 = float(zone.get('y', 0))
        x2 = x1 + float(zone.get('width', 0))
        y2 = y1 + float(zone.get('height', 0))
    else:
        return None
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return {
        'x1': x1,
        'y1': y1,
        'x2': x2,
        'y2': y2,
        'width': max(1.0, x2 - x1),
        'height': max(1.0, y2 - y1),
        'center_x': (x1 + x2) / 2.0,
        'center_y': (y1 + y2) / 2.0
    }


def _track_xy(track):
    if 'x' in track and 'y' in track:
        return float(track['x']), float(track['y'])
    if 'center' in track and track['center'] is not None:
        return float(track['center'][0]), float(track['center'][1])
    return 0.0, 0.0


def _log_ball_trajectory(release_frame, tracks):
    print(f"=== BALL TRAJECTORY: Shot {release_frame} ===")
    print(f"  Total tracks: {len(tracks)}")
    if not tracks:
        return
    first = tracks[0]
    print(f"  Track keys: {list(first.keys())}")
    print(f"  First track raw: {first}")
    if len(tracks) <= 15:
        tracks_to_show = tracks
    else:
        mid = len(tracks) // 2
        tracks_to_show = tracks[:5] + tracks[mid - 2: mid + 3] + tracks[-5:]
    for t in tracks_to_show:
        x, y = _track_xy(t)
        size = (t.get('width', 0) or 0) * (t.get('height', 0) or 0)
        print(
            f"  frame={t.get('frame', '?'):4}, "
            f"x={x:6.1f}, "
            f"y={y:6.1f}, "
            f"size={size:6.0f}"
        )
    all_xy = [_track_xy(t) for t in tracks]
    all_x = [x for x, _ in all_xy]
    all_y = [y for _, y in all_xy]
    all_sizes = [
        (t.get('width', 0) or 0) * (t.get('height', 0) or 0)
        for t in tracks
        if (t.get('width', 0) or 0) > 0 and (t.get('height', 0) or 0) > 0
    ]
    print(f"  X range: {min(all_x):.0f} - {max(all_x):.0f}")
    print(f"  Y range: {min(all_y):.0f} - {max(all_y):.0f}")
    if all_sizes:
        print(f"  Size range: {min(all_sizes):.0f} - {max(all_sizes):.0f}")
        min_size = min(all_sizes)
        size_tracks = [
            t for t in tracks
            if (t.get('width', 0) or 0) > 0 and (t.get('height', 0) or 0) > 0
        ]
        min_size_idx = all_sizes.index(min_size)
        min_size_track = size_tracks[min_size_idx]
        min_x, min_y = _track_xy(min_size_track)
        print(
            f"  Min size at: frame={min_size_track.get('frame', '?')}, "
            f"x={min_x:.0f}, "
            f"y={min_y:.0f}"
        )


def validate_shot_trajectory(ball_tracks, rim_zone, net_zone, camera_position=None):
    """Validate that ball trajectory is consistent with a real shot attempt."""
    if not ball_tracks or len(ball_tracks) < 5:
        return {
            'is_valid_shot': False,
            'confidence': 0.0,
            'reason': 'insufficient_tracks',
            'signals': {}
        }

    rim = _normalize_zone_box(rim_zone)
    net = _normalize_zone_box(net_zone)
    if rim is None:
        return {
            'is_valid_shot': True,
            'confidence': SHOTLAB_TRAJECTORY_VALIDATION_THRESHOLD,
            'reason': 'no_rim_zone',
            'signals': {}
        }

    ordered = sorted(ball_tracks, key=lambda t: t.get('frame', 0))
    early_tracks = ordered[:max(2, len(ordered) // 3)] if len(ordered) >= 6 else ordered[:2]
    late_tracks = ordered[-max(2, len(ordered) // 3):] if len(ordered) >= 6 else ordered[-2:]

    early_x = sum(_track_xy(t)[0] for t in early_tracks) / len(early_tracks)
    early_y = sum(_track_xy(t)[1] for t in early_tracks) / len(early_tracks)
    late_x = sum(_track_xy(t)[0] for t in late_tracks) / len(late_tracks)
    late_y = sum(_track_xy(t)[1] for t in late_tracks) / len(late_tracks)

    rim_center_x = rim['center_x']
    rim_center_y = rim['center_y']
    rim_width = rim['width']
    rim_height = rim['height']

    early_dist_to_rim = math.sqrt((early_x - rim_center_x) ** 2 + (early_y - rim_center_y) ** 2)
    late_dist_to_rim = math.sqrt((late_x - rim_center_x) ** 2 + (late_y - rim_center_y) ** 2)

    approaches_rim = late_dist_to_rim < early_dist_to_rim * 0.85
    ends_near_rim = late_dist_to_rim < rim_width * 5.0

    early_sizes = [
        float(t.get('width', 0)) * float(t.get('height', 0))
        for t in early_tracks
        if float(t.get('width', 0) or 0) > 0 and float(t.get('height', 0) or 0) > 0
    ]
    late_sizes = [
        float(t.get('width', 0)) * float(t.get('height', 0))
        for t in late_tracks
        if float(t.get('width', 0) or 0) > 0 and float(t.get('height', 0) or 0) > 0
    ]

    if early_sizes and late_sizes:
        avg_early_size = sum(early_sizes) / len(early_sizes)
        avg_late_size = sum(late_sizes) / len(late_sizes)
        size_decreases = avg_late_size < avg_early_size * 0.85
        size_ratio = avg_late_size / avg_early_size if avg_early_size > 0 else 1.0
    else:
        size_decreases = False
        size_ratio = 1.0

    y_values = [_track_xy(t)[1] for t in ordered]
    min_y_idx = int(np.argmin(np.array(y_values, dtype=np.float32)))
    trajectory_fraction = min_y_idx / max(1, len(y_values))
    has_arc = 0.2 < trajectory_fraction < 0.8

    direction_changes = 0
    for i in range(2, len(y_values)):
        prev_dir = y_values[i - 1] - y_values[i - 2]
        curr_dir = y_values[i] - y_values[i - 1]
        if prev_dir * curr_dir < 0 and abs(prev_dir) > 3 and abs(curr_dir) > 3:
            direction_changes += 1
    no_bounce_pattern = direction_changes < 3

    rim_region_tolerance = rim_width * 2.0
    entered_rim_region = any(
        abs(_track_xy(t)[0] - rim_center_x) < rim_region_tolerance
        and abs(_track_xy(t)[1] - rim_center_y) < rim_height * 3.0
        for t in ordered
    )

    signals = {
        'approaches_rim': approaches_rim,
        'ends_near_rim': ends_near_rim,
        'size_decreases': size_decreases,
        'size_ratio': size_ratio,
        'has_arc': has_arc,
        'apex_position': trajectory_fraction,
        'no_bounce_pattern': no_bounce_pattern,
        'direction_changes': direction_changes,
        'entered_rim_region': entered_rim_region
    }

    if camera_position == 'behind_shooter':
        primary_signals = [size_decreases, ends_near_rim, no_bounce_pattern]
        secondary_signals = [approaches_rim, entered_rim_region]
    elif camera_position in ('sideline_left', 'sideline_right'):
        primary_signals = [approaches_rim, has_arc, ends_near_rim]
        secondary_signals = [size_decreases, no_bounce_pattern]
    else:
        primary_signals = [approaches_rim or size_decreases, ends_near_rim, no_bounce_pattern]
        secondary_signals = [has_arc, entered_rim_region]

    primary_score = sum(primary_signals) / len(primary_signals)
    secondary_score = sum(secondary_signals) / len(secondary_signals) if secondary_signals else 0.0
    combined_score = primary_score * 0.7 + secondary_score * 0.3

    if combined_score >= SHOTLAB_TRAJECTORY_VALIDATION_THRESHOLD:
        is_valid = True
        reason = 'trajectory_consistent_with_shot'
    elif entered_rim_region and (approaches_rim or size_decreases):
        is_valid = True
        combined_score = max(combined_score, SHOTLAB_TRAJECTORY_VALIDATION_THRESHOLD)
        reason = 'ball_entered_rim_region'
    else:
        is_valid = False
        failing_signals = [
            key for key, value in signals.items()
            if value is False and key not in ('size_ratio', 'apex_position', 'direction_changes')
        ]
        reason = f"failed_signals: {', '.join(failing_signals[:3])}"

    return {
        'is_valid_shot': is_valid,
        'confidence': round(float(combined_score), 3),
        'reason': reason,
        'signals': signals
    }


def is_likely_rebound(ball_tracks, rim_zone, net_zone, camera_position=None):
    """Detect if ball movement pattern suggests a rebound rather than a shot."""
    if not ball_tracks or len(ball_tracks) < 5:
        return {'is_rebound': False, 'confidence': 0.0, 'reason': 'insufficient_tracks'}

    zone = _normalize_zone_box(rim_zone) or _normalize_zone_box(net_zone)
    if zone is None:
        return {'is_rebound': False, 'confidence': 0.0, 'reason': 'no_rim_or_net'}

    ordered = sorted(ball_tracks, key=lambda t: t.get('frame', 0))
    window = max(3, len(ordered) // 4)
    early_tracks = ordered[:window]
    late_tracks = ordered[-window:]

    early_positions = [_track_xy(t) for t in early_tracks]
    late_positions = [_track_xy(t) for t in late_tracks]

    early_x = sum(p[0] for p in early_positions) / len(early_positions)
    early_y = sum(p[1] for p in early_positions) / len(early_positions)
    late_x = sum(p[0] for p in late_positions) / len(late_positions)
    late_y = sum(p[1] for p in late_positions) / len(late_positions)

    early_sizes = [
        float(t.get('width', 0)) * float(t.get('height', 0))
        for t in early_tracks
        if float(t.get('width', 0) or 0) > 0 and float(t.get('height', 0) or 0) > 0
    ]
    late_sizes = [
        float(t.get('width', 0)) * float(t.get('height', 0))
        for t in late_tracks
        if float(t.get('width', 0) or 0) > 0 and float(t.get('height', 0) or 0) > 0
    ]

    if early_sizes and late_sizes:
        avg_early_size = sum(early_sizes) / len(early_sizes)
        avg_late_size = sum(late_sizes) / len(late_sizes)
        size_ratio = avg_late_size / avg_early_size if avg_early_size > 0 else 1.0
    else:
        size_ratio = 1.0

    rim_center_x = zone['center_x']
    rim_center_y = zone['center_y']
    rim_width = zone['width']

    total_movement = math.sqrt((late_x - early_x) ** 2 + (late_y - early_y) ** 2)
    early_dist_to_rim = math.sqrt((early_x - rim_center_x) ** 2 + (early_y - rim_center_y) ** 2)
    late_dist_to_rim = math.sqrt((late_x - rim_center_x) ** 2 + (late_y - rim_center_y) ** 2)

    starts_near_rim = early_dist_to_rim < rim_width * 4.0
    moves_away = late_dist_to_rim > early_dist_to_rim * 1.15
    gets_larger = size_ratio > 1.1
    minimal_movement = total_movement < 20.0
    size_unchanged = 0.9 < size_ratio < 1.1
    no_shrink = size_ratio > 0.85

    if camera_position == 'behind_shooter':
        size_changed_significantly = not (0.85 < size_ratio < 1.15)
        if size_changed_significantly:
            minimal_movement = False

    signals = {
        'starts_near_rim': starts_near_rim,
        'moves_away': moves_away,
        'gets_larger': gets_larger,
        'minimal_movement': minimal_movement,
        'size_unchanged': size_unchanged,
        'no_shrink': no_shrink
    }

    if starts_near_rim and moves_away and gets_larger:
        return {
            'is_rebound': True,
            'confidence': 0.85,
            'reason': 'classic_rebound_pattern',
            'signals': signals
        }

    if starts_near_rim and (moves_away or gets_larger):
        return {
            'is_rebound': True,
            'confidence': 0.70,
            'reason': 'moderate_rebound_pattern',
            'signals': signals
        }

    if camera_position != 'behind_shooter' and minimal_movement and size_unchanged:
        return {
            'is_rebound': True,
            'confidence': 0.65,
            'reason': 'stationary_ball_handling',
            'signals': signals
        }

    if camera_position != 'behind_shooter' and no_shrink and minimal_movement:
        return {
            'is_rebound': True,
            'confidence': 0.60,
            'reason': 'ball_not_traveling_to_rim',
            'signals': signals
        }

    return {
        'is_rebound': False,
        'confidence': 0.0,
        'reason': 'shot_pattern',
        'signals': signals
    }


def _extract_shoulder_y(pose_frames, frame_height):
    if not pose_frames or not frame_height:
        return None

    frames_iter = pose_frames.values() if isinstance(pose_frames, dict) else pose_frames
    for entry in frames_iter:
        landmarks = None
        if entry is None:
            continue
        if hasattr(entry, 'pose_landmarks'):
            landmarks = getattr(entry.pose_landmarks, 'landmark', None)
        elif isinstance(entry, dict):
            if 'pose_landmarks' in entry and hasattr(entry['pose_landmarks'], 'landmark'):
                landmarks = entry['pose_landmarks'].landmark
            elif 'landmarks' in entry:
                landmarks = entry.get('landmarks')
            elif 'landmark' in entry:
                landmarks = entry.get('landmark')
        elif hasattr(entry, 'landmark'):
            landmarks = entry.landmark

        if not landmarks or len(landmarks) <= 12:
            continue

        left = landmarks[11]
        right = landmarks[12]
        left_vis = getattr(left, 'visibility', 0.0)
        right_vis = getattr(right, 'visibility', 0.0)
        if left_vis > 0.5 or right_vis > 0.5:
            left_y = getattr(left, 'y', 0.0)
            right_y = getattr(right, 'y', 0.0)
            return float(min(left_y, right_y)) * float(frame_height)

    return None


def is_likely_dribble(ball_tracks, pose_frames, frame_height, camera_position=None):
    """Detect if ball movement suggests a dribble/ball-handling rather than a shot."""
    if not ball_tracks or len(ball_tracks) < 5:
        return {'is_dribble': False, 'confidence': 0.0, 'reason': 'insufficient_tracks'}

    positions = [_track_xy(t) for t in ball_tracks]
    y_values = [p[1] for p in positions]
    x_values = [p[0] for p in positions]

    min_y = min(y_values)
    max_y = max(y_values)
    avg_y = sum(y_values) / len(y_values)

    y_range = max_y - min_y
    x_range = max(x_values) - min(x_values)

    if frame_height is None:
        frame_height = 720.0

    shoulder_y_estimate = float(frame_height) * 0.35

    ball_stays_low = min_y > shoulder_y_estimate

    direction_changes = 0
    for i in range(2, len(y_values)):
        prev_dir = y_values[i - 1] - y_values[i - 2]
        curr_dir = y_values[i] - y_values[i - 1]
        if prev_dir * curr_dir < 0 and abs(prev_dir) > 3 and abs(curr_dir) > 3:
            direction_changes += 1

    has_bounce_pattern = direction_changes >= 3
    avg_in_lower_half = avg_y > float(frame_height) * 0.5
    limited_x_travel = x_range < float(frame_height) * 0.2
    limited_y_range = y_range < float(frame_height) * 0.15

    x_direction_changes = 0
    for i in range(2, len(x_values)):
        prev_dir = x_values[i - 1] - x_values[i - 2]
        curr_dir = x_values[i] - x_values[i - 1]
        if prev_dir * curr_dir < 0 and abs(prev_dir) > 3 and abs(curr_dir) > 3:
            x_direction_changes += 1

    has_spin_pattern = x_direction_changes >= 2 and direction_changes >= 2

    signals = {
        'ball_stays_low': ball_stays_low,
        'has_bounce_pattern': has_bounce_pattern,
        'avg_in_lower_half': avg_in_lower_half,
        'limited_x_travel': limited_x_travel,
        'limited_y_range': limited_y_range,
        'has_spin_pattern': has_spin_pattern
    }

    if camera_position == 'behind_shooter':
        sizes = [
            float(t.get('width', 0)) * float(t.get('height', 0))
            for t in ball_tracks
            if float(t.get('width', 0) or 0) > 0 and float(t.get('height', 0) or 0) > 0
        ]
        if len(sizes) >= 2:
            min_size = min(sizes)
            max_size = max(sizes)
            size_ratio = max_size / min_size if min_size > 0 else 1.0
            if size_ratio > 1.3:
                return {
                    'is_dribble': False,
                    'confidence': 0.0,
                    'reason': 'size_change_indicates_depth_movement',
                    'signals': signals
                }

    if ball_stays_low and has_bounce_pattern:
        return {
            'is_dribble': True,
            'confidence': 0.80,
            'reason': 'low_ball_with_bouncing',
            'signals': signals
        }

    if has_spin_pattern and (ball_stays_low or avg_in_lower_half):
        return {
            'is_dribble': True,
            'confidence': 0.75,
            'reason': 'spin_dribble_pattern',
            'signals': signals
        }

    if camera_position != 'behind_shooter' and limited_x_travel and limited_y_range:
        return {
            'is_dribble': True,
            'confidence': 0.65,
            'reason': 'stationary_ball_handling',
            'signals': signals
        }

    if avg_in_lower_half and limited_y_range:
        return {
            'is_dribble': True,
            'confidence': 0.60,
            'reason': 'low_stationary_ball',
            'signals': signals
        }

    return {
        'is_dribble': False,
        'confidence': 0.0,
        'reason': 'shot_pattern',
        'signals': signals
    }


def filter_false_positives(
    shots,
    all_ball_tracks,
    rim_zone,
    net_zone,
    pose_frames,
    frame_height,
    camera_position=None,
    debug=None
):
    """Filter out rebounds and dribbles from detected shots."""
    if debug is None:
        debug = {}

    debug['false_positive_filter'] = {
        'input_count': len(shots),
        'rebounds_removed': 0,
        'dribbles_removed': 0,
        'details': []
    }

    if not shots:
        debug['false_positive_filter']['output_count'] = 0
        return []

    ball_ordered, ball_frames = build_ball_track_index(all_ball_tracks or [])
    filtered_shots = []

    for shot in shots:
        start_frame = int(shot.get('start_frame', shot.get('release_frame', 0)))
        end_frame = int(shot.get('end_frame', shot.get('release_frame', start_frame)))
        release_frame = int(shot.get('release_frame', start_frame))

        shot_tracks = get_tracks_in_window(ball_ordered, ball_frames, start_frame, end_frame)

        rebound_result = {'is_rebound': False, 'confidence': 0.0, 'reason': 'disabled'}
        dribble_result = {'is_dribble': False, 'confidence': 0.0, 'reason': 'disabled'}
        if SHOTLAB_FILTER_REBOUNDS:
            rebound_result = is_likely_rebound(shot_tracks, rim_zone, net_zone, camera_position=camera_position)
        if SHOTLAB_FILTER_DRIBBLES:
            dribble_result = is_likely_dribble(shot_tracks, pose_frames, frame_height, camera_position=camera_position)

        print(f"=== FALSE POSITIVE CHECK: Shot {release_frame} ===")
        print(f"  Tracks in window: {len(shot_tracks)}")
        print(
            "  Rebound check: "
            f"is_rebound={rebound_result.get('is_rebound')}, "
            f"confidence={rebound_result.get('confidence', 0):.2f}, "
            f"reason={rebound_result.get('reason')}"
        )
        if rebound_result.get('signals'):
            signals = rebound_result['signals']
            print(
                "    Signals: "
                f"near_rim={signals.get('starts_near_rim')}, "
                f"moves_away={signals.get('moves_away')}, "
                f"gets_larger={signals.get('gets_larger')}, "
                f"minimal_move={signals.get('minimal_movement')}, "
                f"size_unchanged={signals.get('size_unchanged')}"
            )
        print(
            "  Dribble check: "
            f"is_dribble={dribble_result.get('is_dribble')}, "
            f"confidence={dribble_result.get('confidence', 0):.2f}, "
            f"reason={dribble_result.get('reason')}"
        )
        if dribble_result.get('signals'):
            signals = dribble_result['signals']
            print(
                "    Signals: "
                f"low={signals.get('ball_stays_low')}, "
                f"bounce={signals.get('has_bounce_pattern')}, "
                f"spin={signals.get('has_spin_pattern')}, "
                f"limited_x={signals.get('limited_x_travel')}, "
                f"limited_y={signals.get('limited_y_range')}"
            )
        if len(shot_tracks) >= 5:
            early_tracks = shot_tracks[:5]
            late_tracks = shot_tracks[-5:]
            early_x = sum(_track_xy(t)[0] for t in early_tracks) / len(early_tracks)
            late_x = sum(_track_xy(t)[0] for t in late_tracks) / len(late_tracks)
            early_y = sum(_track_xy(t)[1] for t in early_tracks) / len(early_tracks)
            late_y = sum(_track_xy(t)[1] for t in late_tracks) / len(late_tracks)

            early_sizes = [
                float(t.get('width', 0)) * float(t.get('height', 0))
                for t in early_tracks
                if float(t.get('width', 0) or 0) > 0 and float(t.get('height', 0) or 0) > 0
            ]
            late_sizes = [
                float(t.get('width', 0)) * float(t.get('height', 0))
                for t in late_tracks
                if float(t.get('width', 0) or 0) > 0 and float(t.get('height', 0) or 0) > 0
            ]
            avg_early_size = sum(early_sizes) / len(early_sizes) if early_sizes else 0
            avg_late_size = sum(late_sizes) / len(late_sizes) if late_sizes else 0

            print(
                f"  Trajectory: early_pos=({early_x:.0f},{early_y:.0f}), "
                f"late_pos=({late_x:.0f},{late_y:.0f})"
            )
            if avg_early_size > 0:
                print(
                    "  Size change: "
                    f"early={avg_early_size:.0f}, late={avg_late_size:.0f}, "
                    f"ratio={avg_late_size / avg_early_size:.2f}"
                )
            else:
                print("  Size change: N/A")

        if rebound_result['is_rebound'] and rebound_result['confidence'] >= SHOTLAB_REBOUND_CONFIDENCE_THRESHOLD:
            debug['false_positive_filter']['rebounds_removed'] += 1
            debug['false_positive_filter']['details'].append({
                'release_frame': release_frame,
                'filtered_as': 'rebound',
                'confidence': rebound_result['confidence'],
                'reason': rebound_result['reason']
            })
            if SHOTLAB_DEBUG_REJECTED_SHOTS:
                print(
                    f"Filtered shot {release_frame} as rebound "
                    f"(confidence={rebound_result['confidence']:.2f}, reason={rebound_result['reason']})"
                )
            continue

        if dribble_result['is_dribble'] and dribble_result['confidence'] >= SHOTLAB_DRIBBLE_CONFIDENCE_THRESHOLD:
            debug['false_positive_filter']['dribbles_removed'] += 1
            debug['false_positive_filter']['details'].append({
                'release_frame': release_frame,
                'filtered_as': 'dribble',
                'confidence': dribble_result['confidence'],
                'reason': dribble_result['reason']
            })
            if SHOTLAB_DEBUG_REJECTED_SHOTS:
                print(
                    f"Filtered shot {release_frame} as dribble "
                    f"(confidence={dribble_result['confidence']:.2f}, reason={dribble_result['reason']})"
                )
            continue

        filtered_shots.append(shot)

    debug['false_positive_filter']['output_count'] = len(filtered_shots)
    if SHOTLAB_DEBUG_REJECTED_SHOTS:
        print(
            "False positive filter: "
            f"{len(shots)} → {len(filtered_shots)} "
            f"(removed {debug['false_positive_filter']['rebounds_removed']} rebounds, "
            f"{debug['false_positive_filter']['dribbles_removed']} dribbles)"
        )

    return filtered_shots

def update_shotlab_status(stage, detail=None, progress=None):
    shotlab_status['stage'] = stage
    if detail is not None:
        shotlab_status['detail'] = detail
    if progress is not None:
        shotlab_status['progress'] = float(progress)
    shotlab_status['updated_at'] = time.time()

def log_shotlab_summary(
    processing_seconds,
    shots_analysis,
    pose_shot_count,
    dedupe_debug,
    filter_debug,
    ball_debug,
    rim_position,
    rim_zone,
    net_zone,
    transform_matrix,
    warnings=None
):
    total_attempts = len(shots_analysis)
    total_makes = sum(1 for s in shots_analysis if s.get('outcome') == 'make')
    total_misses = total_attempts - total_makes
    make_reasons = defaultdict(int)
    miss_reasons = defaultdict(int)
    for shot in shots_analysis:
        reason = shot.get('debug', {}).get('outcome_reason') or 'unknown'
        if shot.get('outcome') == 'make':
            make_reasons[reason] += 1
        elif shot.get('outcome') == 'miss':
            miss_reasons[reason] += 1

    make_reason = max(make_reasons, key=make_reasons.get) if make_reasons else None
    miss_reason = max(miss_reasons, key=miss_reasons.get) if miss_reasons else None

    dedupe_kept = dedupe_debug.get('kept') if dedupe_debug else None
    dedupe_dropped = dedupe_debug.get('dropped') if dedupe_debug else None
    filter_dropped = filter_debug.get('dropped') if filter_debug else None
    drop_reasons = filter_debug.get('dropped_reasons') if filter_debug else {}

    print("\n=== SHOTLAB ANALYSIS SUMMARY ===")
    print(f"Processing time: {processing_seconds / 60.0:.2f} minutes")
    print(f"Shots detected: {total_attempts}")
    make_suffix = f" ({make_reason})" if make_reason else ""
    miss_suffix = f" ({miss_reason})" if miss_reason else ""
    print(f"  - Makes: {total_makes}{make_suffix}")
    print(f"  - Misses: {total_misses}{miss_suffix}")

    print("\nShot Detection Pipeline:")
    print(f"  - Pose detections: {pose_shot_count}")
    if dedupe_kept is not None and dedupe_dropped is not None:
        print(f"  - After deduplication: {dedupe_kept} (dropped {dedupe_dropped} duplicates)")
    if filter_dropped is not None:
        trajectory = filter_debug.get('trajectory_filter') if filter_debug else None
        if trajectory:
            traj_input = trajectory.get('input_count', 0)
            traj_valid = trajectory.get('valid_shots', 0)
            traj_invalid = trajectory.get('invalid_shots', 0)
            print(f"  - After trajectory validation: {traj_valid} (dropped {traj_invalid})")
        if drop_reasons:
            for reason, count in drop_reasons.items():
                print(f"      - {reason}: {count}")
        dropped_shots = filter_debug.get('dropped_shots') if filter_debug else []
        if dropped_shots:
            for idx, shot in enumerate(dropped_shots, start=1):
                release_frame = shot.get('release_frame')
                reason = shot.get('reason', 'unknown')
                print(f"      - Shot {idx} (release {release_frame}): {reason}")
        false_positive = filter_debug.get('false_positive_filter') if filter_debug else None
        if false_positive:
            output_count = false_positive.get('output_count', None)
            rebounds_removed = false_positive.get('rebounds_removed', 0)
            dribbles_removed = false_positive.get('dribbles_removed', 0)
            if output_count is not None:
                print(f"  - After false positive filter: {output_count}")
            print("  - False positive filter:")
            print(f"      - Rebounds removed: {rebounds_removed}")
            print(f"      - Dribbles removed: {dribbles_removed}")

    print("\nBall Tracking:")
    if ball_debug:
        coverage = ball_debug.get('coverage')
        coverage_pct = f"{coverage * 100:.1f}%" if coverage is not None else "n/a"
        print(f"  - Total tracks: {ball_debug.get('tracks', 0)}")
        print(f"  - Detection coverage: {coverage_pct}")
        print(f"  - Timeouts: {ball_debug.get('timeouts', 0)}")

    print("\nCalibration:")
    rim_available = rim_position is not None or rim_zone is not None
    rim_status = "OK" if rim_available else "MISSING"
    court_status = "OK" if transform_matrix is not None else "Not calibrated"
    net_status = "OK" if net_zone is not None else "Not calibrated"
    print(f"  - Rim: {rim_status}{' ✅' if rim_available else ' ❌'}")
    print(f"  - Net zone: {net_status}")
    print(f"  - Court: {court_status}")

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  ⚠️ {warning}")
    if not rim_available and net_zone is None:
        print("\n⚠️ WARNING: Rim calibration missing - results may be inaccurate!")

def get_player_foot_position_from_landmarks(landmarks, width, height):
    left_ankle = get_3d_point(landmarks, 27, width, height)
    right_ankle = get_3d_point(landmarks, 28, width, height)
    if left_ankle is None or right_ankle is None:
        return None
    return [
        float((left_ankle[0] + right_ankle[0]) / 2.0),
        float((left_ankle[1] + right_ankle[1]) / 2.0)
    ]

def get_player_hip_position_from_landmarks(landmarks, width, height):
    left_hip = get_3d_point(landmarks, 23, width, height)
    right_hip = get_3d_point(landmarks, 24, width, height)
    if left_hip is None or right_hip is None:
        return None
    return [
        float((left_hip[0] + right_hip[0]) / 2.0),
        float((left_hip[1] + right_hip[1]) / 2.0)
    ]

def get_right_wrist_point(landmarks, width, height):
    wrist = get_3d_point(landmarks, 16, width, height)
    if wrist is None:
        return None
    return [float(wrist[0]), float(wrist[1])]

def compute_release_angles(landmarks, width, height):
    right_shoulder = get_3d_point(landmarks, 12, width, height)
    right_elbow = get_3d_point(landmarks, 14, width, height)
    right_wrist = get_3d_point(landmarks, 16, width, height)
    right_index = get_3d_point(landmarks, 20, width, height)
    left_shoulder = get_3d_point(landmarks, 11, width, height)

    required_points = {
        'right_shoulder': right_shoulder,
        'right_elbow': right_elbow,
        'right_wrist': right_wrist
    }
    missing = [name for name, pt in required_points.items() if pt is None]
    if missing:
        if SHOTLAB_DEBUG_POSE:
            count = getattr(compute_release_angles, '_debug_count', 0) + 1
            compute_release_angles._debug_count = count
            if count <= 3:
                visibility = {idx: float(landmarks[idx].visibility) for idx in [11, 12, 14, 16, 20] if idx < len(landmarks)}
                print(f"\n⚠️  compute_release_angles missing {missing} (sample {count})")
                print(f"   visibility: {visibility}")
        return None

    elbow_angle = calculate_3d_angle(right_shoulder, right_elbow, right_wrist)
    if right_index is not None:
        wrist_angle = calculate_3d_angle(right_elbow, right_wrist, right_index)
    else:
        wrist_angle = SHOTLAB_WRIST_FALLBACK_ANGLE
    arm_angle = calculate_3d_angle(left_shoulder, right_shoulder, right_elbow) if left_shoulder is not None else None
    form_score = compute_overall_form(elbow_angle, wrist_angle, arm_angle)

    return {
        'elbow_angle': float(elbow_angle) if elbow_angle is not None else None,
        'wrist_angle': float(wrist_angle) if wrist_angle is not None else None,
        'arm_angle': float(arm_angle) if arm_angle is not None else None,
        'form_score': float(form_score) if form_score is not None else None
    }

def process_video_for_pose(video_path, frame_stride=1, progress_callback=None):
    """Process video for pose landmarks and shot state per frame."""
    if not MEDIAPIPE_AVAILABLE:
        return [], 0.0

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = 0
    pose_frames = []
    last_progress_update = -1
    stats = {
        'total_frames': 0,
        'frames_with_pose': 0,
        'frames_with_angles': 0,
        'frames_with_form_score': 0,
        'missing_landmarks': [],
        'angle_computation_failures': []
    }

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_stride > 1 and frame_idx % frame_stride != 0:
            frame_idx += 1
            continue

        stats['total_frames'] += 1
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)
        h, w, _ = frame.shape
        timestamp = frame_idx / fps if fps else 0.0

        if results.pose_landmarks:
            stats['frames_with_pose'] += 1
            landmarks = results.pose_landmarks.landmark
            state = get_arm_state(landmarks, w, h)
            foot_pos = get_player_foot_position_from_landmarks(landmarks, w, h)
            hip_pos = get_player_hip_position_from_landmarks(landmarks, w, h)
            angles = compute_release_angles(landmarks, w, h)
            if angles is not None:
                stats['frames_with_angles'] += 1
                if angles.get('form_score') is not None:
                    stats['frames_with_form_score'] += 1
                else:
                    if SHOTLAB_DEBUG_POSE and len(stats['angle_computation_failures']) < 3:
                        stats['angle_computation_failures'].append({
                            'frame': frame_idx,
                            'angles': angles,
                            'reason': 'form_score is None'
                        })
            else:
                if SHOTLAB_DEBUG_POSE and len(stats['missing_landmarks']) < 3:
                    stats['missing_landmarks'].append({
                        'frame': frame_idx,
                        'reason': 'angles returned None'
                    })
            right_wrist = get_right_wrist_point(landmarks, w, h)
        else:
            state = "neutral"
            foot_pos = None
            hip_pos = None
            angles = None
            right_wrist = None

        pose_frames.append({
            'frame_idx': frame_idx,
            'timestamp': float(timestamp),
            'state': state,
            'foot_pos': foot_pos,
            'hip_pos': hip_pos,
            'angles': angles,
            'right_wrist': right_wrist,
            'frame_height': h
        })
        frame_idx += 1

        if progress_callback and total_frames > 0:
            progress = min(1.0, frame_idx / total_frames)
            if frame_idx % max(1, 10 * frame_stride) == 0 and progress != last_progress_update:
                last_progress_update = progress
                progress_callback(frame_idx, total_frames, progress)

    cap.release()
    if SHOTLAB_DEBUG_POSE and stats['total_frames'] > 0:
        print("\n=== POSE PROCESSING STATISTICS ===")
        print(f"Total frames processed: {stats['total_frames']}")
        print(f"Frames with pose detected: {stats['frames_with_pose']} ({stats['frames_with_pose']/stats['total_frames']*100:.1f}%)")
        print(f"Frames with angles computed: {stats['frames_with_angles']} ({stats['frames_with_angles']/stats['total_frames']*100:.1f}%)")
        print(f"Frames with form_score: {stats['frames_with_form_score']} ({stats['frames_with_form_score']/stats['total_frames']*100:.1f}%)")
        if stats['missing_landmarks']:
            print(f"\n⚠️  Angles missing in {len(stats['missing_landmarks'])} frames")
            print(f"   Sample failures: {stats['missing_landmarks']}")
        if stats['angle_computation_failures']:
            print(f"\n⚠️  Form score missing in {len(stats['angle_computation_failures'])} frames with angles")
            print(f"   Sample failures: {stats['angle_computation_failures']}")
    return pose_frames, fps

def interpolate_missing_angles(pose_frames):
    """Fill missing angles by interpolating from nearby frames."""
    if not pose_frames:
        return pose_frames
    frames_with_scores = [
        e for e in pose_frames
        if e.get('angles') is not None and e['angles'].get('form_score') is not None
    ]
    if len(frames_with_scores) < 2:
        return pose_frames

    for entry in pose_frames:
        if entry.get('angles') is not None and entry['angles'].get('form_score') is not None:
            continue
        frame_idx = entry.get('frame_idx', 0)
        before = [e for e in frames_with_scores if e.get('frame_idx', 0) < frame_idx]
        after = [e for e in frames_with_scores if e.get('frame_idx', 0) > frame_idx]
        if before and after:
            prev = before[-1]
            nxt = after[0]
            gap = max(1, int(nxt['frame_idx'] - prev['frame_idx']))
            weight = (frame_idx - prev['frame_idx']) / gap
            interpolated = {}
            for key in ['elbow_angle', 'wrist_angle', 'arm_angle', 'form_score']:
                val_prev = prev['angles'].get(key)
                val_next = nxt['angles'].get(key)
                if val_prev is not None and val_next is not None:
                    interpolated[key] = float(val_prev) * (1 - weight) + float(val_next) * weight
            if interpolated:
                entry['angles'] = interpolated
        elif before:
            entry['angles'] = dict(before[-1]['angles'])
        elif after:
            entry['angles'] = dict(after[0]['angles'])
    return pose_frames

def summarize_pose_states(pose_frames):
    counts = defaultdict(int)
    transitions = defaultdict(int)
    last_state = None
    for entry in pose_frames:
        state = entry.get('state', 'unknown')
        counts[state] += 1
        if last_state is not None and state != last_state:
            transitions[f"{last_state}->{state}"] += 1
        last_state = state
    return {
        'state_counts': dict(counts),
        'transitions': dict(transitions),
        'frames_with_pose': int(sum(counts.values()))
    }

def detect_shot_attempts_from_pose_state_machine(pose_frames, fps):
    """Detect multiple shot attempts using state transitions with fallbacks and debug stats."""
    debug = {
        'follow_entries': 0,
        'pre_shot_entries': 0,
        'follow_segments': 0,
        'skipped_min_gap': 0,
        'skipped_no_pre_shot': 0,
        'follow_only_used': 0,
        'velocity_candidates': 0,
        'release_candidates': 0,
        'replaced_close_candidate': 0,
        'allow_follow_only': False
    }
    if not pose_frames or not fps:
        return [], debug

    min_gap_frames = max(1, int(SHOTLAB_SHOT_MIN_GAP_SECONDS * fps))
    max_duration_frames = max(1, int(SHOTLAB_SHOT_MAX_DURATION_SECONDS * fps))
    pre_follow_gap_frames = max(1, int(SHOTLAB_PRE_FOLLOW_MAX_GAP_SECONDS * fps))
    min_release_to_end_frames = max(1, int(0.3 * fps))
    follow_only_lookback_frames = max(1, int(SHOTLAB_FOLLOW_ONLY_LOOKBACK_SECONDS * fps))

    pre_shot_entries = [e for e in pose_frames if e.get('state') == 'pre_shot']
    follow_entries = [e for e in pose_frames if e.get('state') == 'follow_through']
    debug['pre_shot_entries'] = len(pre_shot_entries)
    debug['follow_entries'] = len(follow_entries)

    wrist_entries = [e for e in pose_frames if e.get('right_wrist') is not None]
    velocity_threshold = None
    wrist_velocity_map = {}
    if len(wrist_entries) >= 5:
        velocities = []
        for i in range(1, len(wrist_entries)):
            prev = wrist_entries[i - 1]
            curr = wrist_entries[i]
            dt = max(1e-4, curr['timestamp'] - prev['timestamp'])
            vy_up = -(curr['right_wrist'][1] - prev['right_wrist'][1]) / dt
            velocities.append(vy_up)
            wrist_velocity_map[curr['frame_idx']] = float(vy_up)
        if velocities:
            v_arr = np.array(velocities, dtype=np.float32)
            v_pos = v_arr[v_arr > 0]
            if len(v_pos) > 0:
                velocity_threshold = float(max(100.0, np.percentile(v_pos, 90) * 0.85))

    pre_shot_frames = sorted(e['frame_idx'] for e in pre_shot_entries)

    def has_recent_pre_shot(frame_idx):
        if not pre_shot_frames:
            return False
        pos = bisect.bisect_right(pre_shot_frames, frame_idx)
        if pos == 0:
            return False
        return (frame_idx - pre_shot_frames[pos - 1]) <= pre_follow_gap_frames

    def build_velocity_candidates(allow_follow_only=False):
        if len(wrist_entries) < 5 or velocity_threshold is None:
            return []
        candidates = []
        for i in range(1, len(wrist_entries) - 1):
            prev = wrist_entries[i - 1]
            curr = wrist_entries[i]
            nxt = wrist_entries[i + 1]
            dt_prev = max(1e-4, curr['timestamp'] - prev['timestamp'])
            dt_next = max(1e-4, nxt['timestamp'] - curr['timestamp'])
            vy_prev = -(curr['right_wrist'][1] - prev['right_wrist'][1]) / dt_prev
            vy_next = -(nxt['right_wrist'][1] - curr['right_wrist'][1]) / dt_next
            if vy_prev >= velocity_threshold and vy_prev >= vy_next:
                if SHOTLAB_REQUIRE_PRE_SHOT and pre_shot_frames and not allow_follow_only and not has_recent_pre_shot(curr['frame_idx']):
                    continue
                candidates.append({
                    'frame_idx': curr['frame_idx'],
                    'timestamp': curr['timestamp'],
                    'score': float(vy_prev / velocity_threshold),
                    'source': 'velocity'
                })
        return candidates

    def build_follow_segments():
        if not follow_entries:
            return []
        segment_gap = max(1, int(SHOTLAB_FOLLOW_SEGMENT_GAP_SECONDS * fps))
        segments = []
        current = [follow_entries[0]]
        for entry in follow_entries[1:]:
            if entry['frame_idx'] - current[-1]['frame_idx'] <= segment_gap:
                current.append(entry)
            else:
                segments.append(current)
                current = [entry]
        if current:
            segments.append(current)
        return segments

    follow_segments = build_follow_segments()
    debug['follow_segments'] = len(follow_segments)
    allow_follow_only = SHOTLAB_ALLOW_FOLLOW_ONLY and len(pre_shot_entries) < max(6, int(0.03 * len(pose_frames)))
    follow_candidates = []
    for segment in follow_segments:
        best = segment[0]
        best_score = 1.0
        if wrist_velocity_map:
            max_v = None
            for entry in segment:
                v = wrist_velocity_map.get(entry['frame_idx'])
                if v is None:
                    continue
                if max_v is None or v > max_v:
                    max_v = v
                    best = entry
            if max_v is not None and velocity_threshold:
                best_score = float(max_v / velocity_threshold)
        if SHOTLAB_REQUIRE_PRE_SHOT and pre_shot_frames and not allow_follow_only and not has_recent_pre_shot(best['frame_idx']):
            debug['skipped_no_pre_shot'] += 1
            continue
        follow_candidates.append({
            'frame_idx': best['frame_idx'],
            'timestamp': best.get('timestamp', 0.0),
            'score': best_score,
            'source': 'follow'
        })

    velocity_candidates = build_velocity_candidates(allow_follow_only=allow_follow_only) if SHOTLAB_USE_VELOCITY_CANDIDATES else []
    debug['velocity_candidates'] = len(velocity_candidates)

    release_candidates = follow_candidates + velocity_candidates
    if not release_candidates:
        return [], debug

    release_candidates.sort(key=lambda c: (c['frame_idx'], -c['score']))
    debug['release_candidates'] = len(release_candidates)

    follow_gaps = [
        follow_entries[i]['frame_idx'] - follow_entries[i - 1]['frame_idx']
        for i in range(1, len(follow_entries))
        if follow_entries[i]['frame_idx'] > follow_entries[i - 1]['frame_idx']
    ]
    if follow_gaps:
        median_gap = int(np.median(np.array(follow_gaps, dtype=np.float32)))
        adaptive_gap = max(int(0.3 * fps), int(median_gap * 0.7))
        min_gap_frames = max(1, min(min_gap_frames, adaptive_gap))

    debug['allow_follow_only'] = allow_follow_only

    def build_shot_from_release(release_frame, release_time):
        # Find the nearest preceding pre_shot within the allowed gap.
        candidates = [
            e for e in pre_shot_entries
            if 0 <= release_frame - e['frame_idx'] <= pre_follow_gap_frames
        ]
        if candidates:
            start_entry = max(candidates, key=lambda e: e['frame_idx'])
            start_frame = start_entry['frame_idx']
            start_time = start_entry.get('timestamp', 0.0)
        elif allow_follow_only:
            start_frame = max(0, release_frame - follow_only_lookback_frames)
            start_time = release_time
            debug['follow_only_used'] += 1
        else:
            debug['skipped_no_pre_shot'] += 1
            return None

        end_frame = release_frame + max_duration_frames
        for entry in pose_frames:
            if entry['frame_idx'] <= release_frame:
                continue
            if entry['frame_idx'] - release_frame < min_release_to_end_frames:
                continue
            if entry.get('state') in ('neutral', 'pre_shot'):
                end_frame = entry['frame_idx']
                break
        end_frame = min(end_frame, pose_frames[-1]['frame_idx'])
        return {
            'start_frame': start_frame,
            'release_frame': release_frame,
            'end_frame': end_frame,
            'timestamp': release_time if release_time is not None else start_time
        }

    shots = []
    last_release_frame = -min_gap_frames
    last_score = 0.0

    for cand in release_candidates:
        release_frame = cand['frame_idx']
        release_time = cand.get('timestamp', 0.0)
        score = float(cand.get('score', 1.0))
        gap = release_frame - last_release_frame

        if shots and gap < min_gap_frames:
            # Allow replacement if this candidate is much stronger and not too close.
            if gap > int(0.35 * min_gap_frames) and score > last_score * 1.35:
                replacement = build_shot_from_release(release_frame, release_time)
                if replacement is not None:
                    shots[-1] = replacement
                    last_release_frame = release_frame
                    last_score = score
                    debug['replaced_close_candidate'] += 1
                continue
            debug['skipped_min_gap'] += 1
            continue

        shot = build_shot_from_release(release_frame, release_time)
        if shot is None:
            continue
        shots.append(shot)
        last_release_frame = release_frame
        last_score = score

    debug['shots_detected'] = len(shots)
    return shots, debug

def detect_shot_attempts_from_pose_skeleton(pose_frames, fps):
    """Detect shots using skeleton-viewer recording logic (pre_shot -> follow_through before neutral)."""
    debug = {
        'pre_shot_entries': 0,
        'follow_entries': 0,
        'cancelled_no_follow': 0,
        'shots_detected': 0,
        'mode': 'skeleton'
    }
    if not pose_frames or not fps:
        return [], debug

    pre_shot_entries = [e for e in pose_frames if e.get('state') == 'pre_shot']
    follow_entries = [e for e in pose_frames if e.get('state') == 'follow_through']
    debug['pre_shot_entries'] = len(pre_shot_entries)
    debug['follow_entries'] = len(follow_entries)

    min_gap_frames = max(1, int(SHOTLAB_SHOT_MIN_GAP_SECONDS * fps))

    shots = []
    in_shot = False
    seen_follow = False
    start_frame = None
    start_time = None
    release_frame = None
    release_time = None
    last_release_frame = -min_gap_frames

    for entry in pose_frames:
        state = entry.get('state', 'neutral')
        frame_idx = int(entry.get('frame_idx', 0))
        timestamp = entry.get('timestamp', 0.0)

        if not in_shot:
            if state == 'pre_shot':
                if frame_idx - last_release_frame < min_gap_frames:
                    continue
                in_shot = True
                seen_follow = False
                start_frame = frame_idx
                start_time = timestamp
                release_frame = None
                release_time = None
            continue

        # in_shot
        if not seen_follow:
            if state == 'follow_through':
                seen_follow = True
                release_frame = frame_idx
                release_time = timestamp
            elif state == 'neutral':
                in_shot = False
                seen_follow = False
                start_frame = None
                start_time = None
                release_frame = None
                release_time = None
                debug['cancelled_no_follow'] += 1
        else:
            if state == 'neutral':
                end_frame = frame_idx
                if release_frame is not None:
                    shots.append({
                        'start_frame': start_frame,
                        'release_frame': release_frame,
                        'end_frame': end_frame,
                        'timestamp': float(release_time if release_time is not None else start_time or 0.0)
                    })
                    last_release_frame = release_frame
                in_shot = False
                seen_follow = False
                start_frame = None
                start_time = None
                release_frame = None
                release_time = None

    if in_shot and seen_follow and release_frame is not None:
        end_frame = int(pose_frames[-1].get('frame_idx', release_frame))
        shots.append({
            'start_frame': start_frame,
            'release_frame': release_frame,
            'end_frame': end_frame,
            'timestamp': float(release_time if release_time is not None else start_time or 0.0)
        })

    debug['shots_detected'] = len(shots)
    return shots, debug

def detect_shot_attempts_from_pose_hybrid(pose_frames, fps):
    """Multi-signal scoring shot detection (pose + jump + wrist velocity)."""
    debug = {
        'pre_shot_entries': 0,
        'follow_entries': 0,
        'velocity_candidates': 0,
        'score_candidates': 0,
        'kept_after_dedupe': 0,
        'jump_rejected': 0,
        'jump_missing': 0,
        'shots_detected': 0,
        'mode': 'score'
    }
    if not pose_frames or not fps:
        return [], debug

    pre_shot_entries = [e for e in pose_frames if e.get('state') == 'pre_shot']
    follow_entries = [e for e in pose_frames if e.get('state') == 'follow_through']
    debug['pre_shot_entries'] = len(pre_shot_entries)
    debug['follow_entries'] = len(follow_entries)

    min_gap_frames = max(1, int(SHOTLAB_SHOT_MIN_GAP_SECONDS * fps))
    window_frames = max(3, int(0.6 * fps))
    min_end_gap_frames = max(1, int(0.4 * fps))

    # Build wrist velocity map.
    wrist_entries = [e for e in pose_frames if e.get('right_wrist') is not None]
    wrist_velocity = {}
    velocities = []
    for i in range(1, len(wrist_entries)):
        prev = wrist_entries[i - 1]
        curr = wrist_entries[i]
        dt = max(1e-4, curr['timestamp'] - prev['timestamp'])
        vy_up = -(curr['right_wrist'][1] - prev['right_wrist'][1]) / dt
        wrist_velocity[curr['frame_idx']] = float(vy_up)
        if vy_up > 0:
            velocities.append(float(vy_up))

    vel_threshold = None
    if velocities:
        base = float(np.percentile(np.array(velocities, dtype=np.float32), 85))
        vel_threshold = max(20.0, base * 0.7)
    spike_frames = set()
    if vel_threshold is not None:
        for frame_idx, vel in wrist_velocity.items():
            if vel >= vel_threshold:
                spike_frames.add(frame_idx)
    debug['velocity_candidates'] = len(spike_frames)

    # Build pose index map.
    pose_by_frame = {int(e['frame_idx']): e for e in pose_frames}
    sorted_frames = sorted(pose_by_frame.keys())

    def get_window_indices(center):
        start = max(sorted_frames[0], center - window_frames)
        end = min(sorted_frames[-1], center + window_frames)
        return [f for f in sorted_frames if start <= f <= end]

    def find_first_state_after(frames, state, after_frame):
        for f in frames:
            if f > after_frame and pose_by_frame[f].get('state') == state:
                return f
        return None

    def find_last_state_before(frames, state, before_frame):
        for f in reversed(frames):
            if f < before_frame and pose_by_frame[f].get('state') == state:
                return f
        return None

    def jump_confirmed_in_window(frames):
        positions = []
        for f in frames:
            entry = pose_by_frame.get(f)
            if not entry:
                continue
            pos = entry.get('foot_pos') or entry.get('hip_pos')
            if pos is None:
                continue
            positions.append((f, pos[1], entry.get('frame_height')))
        if len(positions) < SHOTLAB_JUMP_MIN_FRAMES:
            return None
        positions.sort(key=lambda x: x[0])
        sample_count = min(3, len(positions))
        baseline = float(np.median(np.array([y for _, y, _ in positions[:sample_count]], dtype=np.float32)))
        min_y = min(y for _, y, _ in positions)
        frame_height = next((h for _, _, h in positions if h), None) or 720
        threshold = max(4.0, SHOTLAB_JUMP_MIN_FRAC * frame_height)
        return (baseline - min_y) >= threshold

    # Seed candidates from follow_through and wrist spikes.
    seeds = set(spike_frames)
    for entry in follow_entries:
        seeds.add(int(entry['frame_idx']))
    if not seeds:
        return [], debug

    candidates = []
    for seed in sorted(seeds):
        window = get_window_indices(seed)
        if not window:
            continue
        states = [pose_by_frame[f].get('state', 'neutral') for f in window]
        has_pre = 'pre_shot' in states
        has_follow = 'follow_through' in states
        has_spike = any(f in spike_frames for f in window)
        jump_ok = jump_confirmed_in_window(window)

        score = 0
        if has_pre:
            score += 2
        if has_follow:
            score += 2
        if has_spike:
            score += 2
        if jump_ok:
            score += 3

        if score < 5:
            continue

        # Determine release frame: first follow_through in window, else max velocity.
        release_frame = None
        if has_follow:
            release_frame = next((f for f in window if pose_by_frame[f].get('state') == 'follow_through'), None)
        if release_frame is None and has_spike:
            release_frame = max(window, key=lambda f: wrist_velocity.get(f, 0.0))
        if release_frame is None:
            release_frame = seed

        start_frame = find_last_state_before(window, 'pre_shot', release_frame) or max(window[0], release_frame - int(0.4 * fps))
        end_frame = find_first_state_after(window, 'pre_shot', release_frame)
        if end_frame is None:
            end_frame = find_first_state_after(window, 'neutral', release_frame)
        if end_frame is None:
            end_frame = min(window[-1], release_frame + int(1.2 * fps))

        if SHOTLAB_REQUIRE_JUMP:
            if jump_ok is False:
                debug['jump_rejected'] += 1
                continue
            if jump_ok is None:
                debug['jump_missing'] += 1

        candidates.append({
            'start_frame': int(start_frame),
            'release_frame': int(release_frame),
            'end_frame': int(max(end_frame, release_frame + min_end_gap_frames)),
            'timestamp': float(pose_by_frame[release_frame].get('timestamp', 0.0)),
            'score': score
        })

    debug['score_candidates'] = len(candidates)
    if not candidates:
        return [], debug

    # Deduplicate by release frame proximity, keep highest score.
    candidates.sort(key=lambda c: (c['release_frame'], -c['score']))
    shots = []
    for cand in candidates:
        if not shots:
            shots.append(cand)
            continue
        if cand['release_frame'] - shots[-1]['release_frame'] < min_gap_frames:
            if cand['score'] > shots[-1].get('score', 0):
                shots[-1] = cand
            continue
        shots.append(cand)

    debug['kept_after_dedupe'] = len(shots)
    debug['shots_detected'] = len(shots)
    return shots, debug

def detect_shot_attempts_from_pose(pose_frames, fps):
    """Select shot detection strategy for ShotLab sessions."""
    mode = (SHOTLAB_SHOT_DETECTION_MODE or 'state_machine').lower()
    if mode == 'hybrid':
        return detect_shot_attempts_from_pose_hybrid(pose_frames, fps)
    if mode == 'skeleton':
        return detect_shot_attempts_from_pose_skeleton(pose_frames, fps)
    return detect_shot_attempts_from_pose_state_machine(pose_frames, fps)

def detect_shot_attempts_from_pose_webcam(pose_frames, fps):
    """Detect shots using the webcam logic: pre_shot → follow_through before returning to neutral."""
    debug = {
        'segments': 0,
        'valid_segments': 0,
        'shots_detected': 0
    }
    if not pose_frames or not fps:
        return [], debug

    shots = []
    segment = []
    for entry in pose_frames:
        state = entry.get('state', 'neutral')
        if state == 'neutral':
            if segment:
                debug['segments'] += 1
                shot = _build_shot_from_segment(segment, fps)
                if shot is not None:
                    shots.append(shot)
                    debug['valid_segments'] += 1
                segment = []
            continue
        segment.append(entry)

    if segment:
        debug['segments'] += 1
        shot = _build_shot_from_segment(segment, fps)
        if shot is not None:
            shots.append(shot)
            debug['valid_segments'] += 1

    debug['shots_detected'] = len(shots)
    return shots, debug

def _build_shot_from_segment(segment, fps):
    """Return a shot dict if the segment contains pre_shot followed by follow_through."""
    pre_idx = None
    follow_idx = None
    for idx, entry in enumerate(segment):
        if pre_idx is None and entry.get('state') == 'pre_shot':
            pre_idx = idx
        if pre_idx is not None and entry.get('state') == 'follow_through':
            follow_idx = idx
            break

    if pre_idx is None or follow_idx is None:
        return None

    start_entry = segment[pre_idx]
    release_entry = segment[follow_idx]
    start_frame = int(start_entry['frame_idx'])
    release_frame = int(release_entry['frame_idx'])

    # End frame: first neutral after follow_through isn't in segment; use last entry.
    end_frame = int(segment[-1]['frame_idx'])
    timestamp = release_entry.get('timestamp', start_entry.get('timestamp', 0.0))

    if SHOTLAB_MIN_SHOT_DURATION_FRAMES > 0:
        if (end_frame - start_frame) < SHOTLAB_MIN_SHOT_DURATION_FRAMES:
            return None

    return {
        'start_frame': start_frame,
        'release_frame': release_frame,
        'end_frame': end_frame,
        'timestamp': float(timestamp) if timestamp is not None else 0.0
    }

def get_nearest_pose_entry(pose_frames, frame_idx):
    if not pose_frames:
        return None
    nearest = min(pose_frames, key=lambda e: abs(e['frame_idx'] - frame_idx))
    return nearest

def get_pose_entry_with_angles(pose_frames, frame_idx, max_frame_gap):
    """Find the closest pose entry with angle data near a target frame."""
    best = None
    best_gap = None
    for entry in pose_frames:
        if not entry.get('angles'):
            continue
        gap = abs(entry['frame_idx'] - frame_idx)
        if gap > max_frame_gap:
            continue
        if best is None or gap < best_gap:
            best = entry
            best_gap = gap
    return best

def merge_frame_windows(windows):
    if not windows:
        return []
    ordered = sorted(windows, key=lambda w: (w[0], w[1]))
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + 1:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged

def build_ball_windows_from_shots(shot_attempts, total_frames, fps):
    if not shot_attempts or total_frames <= 0 or not fps:
        return []
    before = max(0, int(SHOTLAB_BALL_WINDOW_BEFORE_SECONDS * fps))
    after = max(0, int(SHOTLAB_BALL_WINDOW_AFTER_SECONDS * fps))
    last_frame = max(0, total_frames - 1)
    windows = []
    for shot in shot_attempts:
        release = int(shot.get('release_frame', shot.get('start_frame', 0)))
        end_base = int(max(release, shot.get('end_frame', release)))
        start = max(0, release - before)
        end = min(last_frame, end_base + after)
        if end >= start:
            windows.append((start, end))
    return merge_frame_windows(windows)

def process_video_for_ball_tracking(
    video_path,
    frame_stride=1,
    shot_attempts=None,
    fps=None,
    progress_callback=None,
    collection_context=None
):
    """Track basketball positions across the video."""
    detector = get_detection_model()
    if detector.model is None:
        return [], {'processed_frames': 0, 'timeouts': 0, 'errors': 0, 'total_frames': 0, 'tracks': 0}

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tracks = []
    last_progress_update = -1
    timeout_count = 0
    error_count = 0
    processed_frames = 0
    window_frames_processed = 0
    detected_frames = 0
    debug_done = False

    release_frames = {
        int(shot.get('release_frame'))
        for shot in (shot_attempts or [])
        if shot.get('release_frame') is not None
    }
    collector = None
    if collection_context and collection_context.get('session_id'):
        collector = TrainingDataCollector(
            collection_context['session_id'],
            video_metadata=collection_context.get('video_metadata')
        )
        if Config.ENABLE_VIDEO_DEDUPLICATION and collector.storage:
            is_dup, video_hash = collector.storage.is_video_processed(
                video_path,
                session_id=collector.session_id
            )
            collector.is_duplicate = is_dup
            collector.video_hash = video_hash

    # Only run ball detection near detected shot attempts to reduce cost.
    shot_windows = build_ball_windows_from_shots(shot_attempts or [], total_frames, fps)
    if not shot_windows and total_frames > 0:
        shot_windows = [(0, max(0, total_frames - 1))]
    total_window_frames = sum((end - start + 1) for start, end in shot_windows) if shot_windows else 0

    local_tracker = sv.ByteTrack() if SUPERVISION_AVAILABLE else None

    for window_idx, (win_start, win_end) in enumerate(shot_windows):
        window_start_time = time.time()
        print(f"Processing shot window {window_idx + 1}/{len(shot_windows)} (frames {win_start}-{win_end})")
        if total_frames > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, win_start)
        frame_idx = win_start
        while frame_idx <= win_end:
            ret, frame = cap.read()
            if not ret:
                break
            if SHOTLAB_DEBUG_BALL and not debug_done:
                debug_done = True
                debug_ball_detection_frame(frame, frame_idx, detector)
            window_frames_processed += 1
            if frame_stride > 1 and frame_idx % frame_stride != 0:
                frame_idx += 1
                continue

            processed_frames += 1
            try:
                detections = detect_basketball_local(frame)
            except Exception as e:
                error_count += 1
                print(f"ShotLab ball detection error at frame {frame_idx}: {e}")
                frame_idx += 1
                continue
            if detections is not None and len(detections) > 0:
                detected_frames += 1

            tracked = False
            if SUPERVISION_AVAILABLE and local_tracker is not None:
                try:
                    tracked_detections = local_tracker.update_with_detections(detections)
                    if len(tracked_detections) > 0:
                        confs = tracked_detections.confidence if tracked_detections.confidence is not None else None
                        idx = int(np.argmax(confs)) if confs is not None else 0
                        x1, y1, x2, y2 = tracked_detections.xyxy[idx]
                        tracks.append({
                            'frame': frame_idx,
                            'x': float((x1 + x2) / 2.0),
                            'y': float((y1 + y2) / 2.0),
                            'width': float(x2 - x1),
                            'height': float(y2 - y1),
                            'confidence': float(confs[idx]) if confs is not None else None,
                            'tracker_id': int(tracked_detections.tracker_id[idx]) if tracked_detections.tracker_id is not None else None
                        })
                        tracked = True
                except Exception:
                    tracked = False

            if not tracked:
                if len(detections) > 0:
                    confs = detections.confidence if detections.confidence is not None else None
                    idx = int(np.argmax(confs)) if confs is not None else 0
                    x1, y1, x2, y2 = detections.xyxy[idx]
                    tracks.append({
                        'frame': frame_idx,
                        'x': float((x1 + x2) / 2.0),
                        'y': float((y1 + y2) / 2.0),
                        'width': float(x2 - x1),
                        'height': float(y2 - y1),
                        'confidence': float(confs[idx]) if confs is not None else None,
                        'tracker_id': None
                    })
            current_idx = frame_idx
            if collector:
                frame_metadata = {
                    'shot_detected_by_pose': True,
                    'window_index': int(window_idx),
                    'window_start': int(win_start),
                    'window_end': int(win_end),
                    'is_release_point': current_idx in release_frames,
                    'model_type': detector.model_label
                }
                if collector.should_save_frame(current_idx, detections, frame_metadata):
                    collector.save_frame_async(frame, detections, frame_metadata, current_idx)

            frame_idx += 1

            if progress_callback and total_window_frames > 0:
                progress = min(1.0, window_frames_processed / total_window_frames)
                if processed_frames % max(1, 10 * frame_stride) == 0 and progress != last_progress_update:
                    last_progress_update = progress
                    progress_callback(window_frames_processed, total_window_frames, progress)
        elapsed = time.time() - window_start_time
        print(f"Finished window {window_idx + 1}/{len(shot_windows)} in {elapsed:.1f}s")

    cap.release()
    if collector and collector.storage and not collector.is_duplicate:
        try:
            collector.storage.mark_video_processed(
                video_path,
                video_hash=collector.video_hash,
                session_id=collector.session_id
            )
        except Exception as exc:
            print(f"Warning: unable to mark video processed: {exc}")
    return tracks, {
        'processed_frames': processed_frames,
        'timeouts': timeout_count,
        'errors': error_count,
        'total_frames': total_frames,
        'tracks': len(tracks),
        'coverage': float(detected_frames / processed_frames) if processed_frames else 0.0,
        'windows': shot_windows,
        'window_frames': total_window_frames,
        'window_count': len(shot_windows),
        'stride': frame_stride
    }

def filter_shots_by_ball_tracks(shot_attempts, ball_tracks, fps, pose_frames=None):
    """Filter shot attempts using ball track consistency to reduce false positives."""
    debug = {
        'kept': 0,
        'dropped': 0,
        'dropped_reasons': defaultdict(int)
    }
    if not shot_attempts:
        return [], debug
    if not ball_tracks or not fps:
        debug['dropped'] = len(shot_attempts)
        debug['dropped_reasons']['no_ball_tracks'] += len(shot_attempts)
        return [], debug

    tracks_by_frame = sorted(ball_tracks, key=lambda t: t['frame'])
    frames = [t['frame'] for t in tracks_by_frame]
    pre = max(0, int(SHOTLAB_BALL_VALIDATE_PRE_SECONDS * fps))
    post = max(1, int(SHOTLAB_BALL_VALIDATE_POST_SECONDS * fps))
    min_points = max(1, SHOTLAB_BALL_VALIDATE_MIN_POINTS)
    hand_window = max(0, int(SHOTLAB_BALL_VALIDATE_HAND_WINDOW_SECONDS * fps))
    hand_dist = float(SHOTLAB_BALL_VALIDATE_MAX_HAND_DIST_PX)

    filtered = []
    for shot in shot_attempts:
        release = int(shot.get('release_frame', shot.get('start_frame', 0)))
        window_start = max(0, release - pre)
        window_end = release + post
        start_idx = bisect.bisect_left(frames, window_start)
        end_idx = bisect.bisect_right(frames, window_end)
        window_tracks = tracks_by_frame[start_idx:end_idx]
        if len(window_tracks) < min_points:
            debug['dropped'] += 1
            debug['dropped_reasons']['ball_points_insufficient'] += 1
            continue

        if SHOTLAB_BALL_VALIDATE_REQUIRE_ARC:
            up_moves = 0
            down_moves = 0
            for i in range(1, len(window_tracks)):
                dy = window_tracks[i]['y'] - window_tracks[i - 1]['y']
                if dy < -1:
                    up_moves += 1
                elif dy > 1:
                    down_moves += 1
            if up_moves == 0 or down_moves == 0:
                debug['dropped'] += 1
                debug['dropped_reasons']['ball_no_arc'] += 1
                continue

        closest_release_frame = None
        if pose_frames is not None and hand_window >= 0:
            wrist_entry = get_nearest_pose_entry(pose_frames, release)
            wrist = wrist_entry.get('right_wrist') if wrist_entry else None
            if wrist:
                hand_start = max(0, release - hand_window)
                hand_end = release + hand_window
                hand_start_idx = bisect.bisect_left(frames, hand_start)
                hand_end_idx = bisect.bisect_right(frames, hand_end)
                hand_tracks = tracks_by_frame[hand_start_idx:hand_end_idx]
                if not hand_tracks:
                    debug['dropped'] += 1
                    debug['dropped_reasons']['ball_far_from_hand'] += 1
                    continue
                min_dist = None
                min_frame = None
                for track in hand_tracks:
                    dx = track['x'] - wrist[0]
                    dy = track['y'] - wrist[1]
                    dist = (dx * dx + dy * dy) ** 0.5
                    if min_dist is None or dist < min_dist:
                        min_dist = dist
                        min_frame = track['frame']
                if min_dist is None or min_dist > hand_dist:
                    debug['dropped'] += 1
                    debug['dropped_reasons']['ball_far_from_hand'] += 1
                    continue
                closest_release_frame = min_frame

        shot_entry = dict(shot)
        if closest_release_frame is not None:
            shot_entry['release_frame'] = int(closest_release_frame)
            if fps:
                shot_entry['timestamp'] = float(closest_release_frame / fps)
        filtered.append(shot_entry)

    debug['kept'] = len(filtered)
    return filtered, debug

def mark_shots_with_ball_validation(shots, filtered_shots, fps):
    """Mark shots with a ball_valid flag based on filtered shots proximity."""
    if not shots:
        return shots
    if not filtered_shots or not fps:
        for shot in shots:
            shot['ball_valid'] = False
        return shots

    tolerance = max(1, int(0.2 * fps))
    filtered_releases = [
        int(s.get('release_frame', s.get('start_frame', 0)))
        for s in filtered_shots
    ]
    for shot in shots:
        release = int(shot.get('release_frame', shot.get('start_frame', 0)))
        shot['ball_valid'] = any(abs(release - fr) <= tolerance for fr in filtered_releases)
    return shots

def build_ball_track_index(ball_tracks):
    if not ball_tracks:
        return [], []
    ordered = sorted(ball_tracks, key=lambda t: t.get('frame', 0))
    frames = [int(t.get('frame', 0)) for t in ordered]
    return ordered, frames

def get_tracks_in_window(ordered, frames, start_frame, end_frame):
    if not ordered:
        return []
    start_idx = bisect.bisect_left(frames, int(start_frame))
    end_idx = bisect.bisect_right(frames, int(end_frame))
    return ordered[start_idx:end_idx]

def compute_ball_quality(ball_tracks, start_frame, end_frame, fps, stride=1):
    """Compute a 0-1 quality score for ball tracking in a shot window."""
    if not ball_tracks or fps is None:
        return 0.0
    expected_frames = max(1, int(end_frame - start_frame + 1))
    expected_detections = max(1, int(math.ceil(expected_frames / max(1, stride))))
    coverage = min(1.0, len(ball_tracks) / expected_detections)

    continuity = 0.0
    if len(ball_tracks) > 1:
        frame_gaps = [
            max(1, int(ball_tracks[i]['frame'] - ball_tracks[i - 1]['frame']))
            for i in range(1, len(ball_tracks))
        ]
        avg_gap = float(np.mean(np.array(frame_gaps, dtype=np.float32))) if frame_gaps else 0.0
        avg_gap_norm = avg_gap / max(1.0, float(stride))
        continuity = 1.0 / (1.0 + avg_gap_norm / 3.0)

    smoothness = 0.0
    if len(ball_tracks) >= 3:
        positions = np.array([[t['x'], t['y']] for t in ball_tracks], dtype=np.float32)
        velocities = np.diff(positions, axis=0)
        if len(velocities) >= 2:
            accelerations = np.diff(velocities, axis=0)
            accel_mag = np.linalg.norm(accelerations, axis=1)
            avg_accel = float(np.mean(accel_mag)) if len(accel_mag) else 0.0
            smoothness = 1.0 / (1.0 + avg_accel / 25.0)

    quality = 0.4 * coverage + 0.3 * continuity + 0.3 * smoothness
    return float(max(0.0, min(1.0, quality)))

def classify_shot_outcome_tiered(ball_tracks, rim_position, net_zone, shot_start, shot_end, ball_quality):
    """Tiered outcome classification with quality-aware fallbacks."""
    if not ball_tracks:
        return 'unknown', {'reason': 'no_ball_tracks', 'trajectory_points': 0, 'tier': 'none', 'confidence': 0.0}

    track_count = len(ball_tracks)

    if net_zone:
        if ball_quality >= 0.6 and track_count >= 8:
            outcome, debug = analyze_shot_outcome_net_zone_with_debug(ball_tracks, net_zone, shot_start, shot_end)
            debug['tier'] = 'net_zone_full'
            debug['confidence'] = debug.get('confidence', 0.75 if outcome != 'unknown' else 0.4)
            return outcome, debug

        if ball_quality >= 0.3 and track_count >= 4:
            outcome, debug = analyze_shot_outcome_net_zone_with_debug(ball_tracks, net_zone, shot_start, shot_end)
            debug['tier'] = 'net_zone_partial'
            if outcome == 'unknown':
                return 'miss', {
                    'reason': 'net_zone_partial_no_signal',
                    'trajectory_points': track_count,
                    'tier': 'net_zone_partial',
                    'confidence': 0.45
                }
            debug['confidence'] = min(0.7, debug.get('confidence', 0.6))
            return outcome, debug

        return 'miss', {
            'reason': 'net_zone_low_quality_default_miss',
            'trajectory_points': track_count,
            'tier': 'net_zone_low',
            'confidence': 0.35
        }

    if not rim_position:
        return 'unknown', {'reason': 'no_rim_position', 'trajectory_points': 0, 'tier': 'none', 'confidence': 0.0}

    if ball_quality >= 0.6 and track_count >= 10:
        outcome, debug = analyze_shot_outcome_with_debug(ball_tracks, rim_position, shot_start, shot_end)
        debug['tier'] = 'full'
        debug['confidence'] = 0.8 if outcome != 'unknown' else 0.4
        return outcome, debug

    if ball_quality >= 0.3 and track_count >= 5:
        rim_center_x = rim_position['x']
        rim_center_y = rim_position['y']
        rim_width = rim_position.get('width', 0)
        rim_height = rim_position.get('height', 0)
        rim_radius_x = rim_width / 2.0 if rim_width else 20.0
        rim_radius_y = rim_height / 2.0 if rim_height else 18.0
        x_tolerance = rim_radius_x * 1.1
        y_tolerance = rim_radius_y * 0.9

        ordered = sorted(ball_tracks, key=lambda t: t['frame'])
        for i in range(len(ordered) - 1):
            curr = ordered[i]
            next_pt = ordered[i + 1]
            if next_pt['y'] <= curr['y']:
                continue
            near_rim = abs(curr['x'] - rim_center_x) <= x_tolerance and abs(curr['y'] - rim_center_y) <= y_tolerance
            if near_rim:
                return 'make', {
                    'reason': 'partial_descending_near_rim',
                    'trajectory_points': track_count,
                    'tier': 'partial',
                    'confidence': 0.6
                }
        return 'miss', {
            'reason': 'partial_no_clear_make',
            'trajectory_points': track_count,
            'tier': 'partial',
            'confidence': 0.5
        }

    # Low-quality tracking: default to miss (to minimize unknowns).
    return 'miss', {
        'reason': 'low_quality_default_miss',
        'trajectory_points': track_count,
        'tier': 'low',
        'confidence': 0.35
    }

def dedupe_shots_by_release(shots, fps, min_gap_seconds=SHOTLAB_SHOT_DEDUPE_SECONDS):
    """Remove near-duplicate shots based on release frame proximity."""
    debug = {
        'kept': 0,
        'dropped': 0,
        'replaced': 0
    }
    if not shots or not fps:
        debug['kept'] = len(shots) if shots else 0
        return shots or [], debug

    min_gap_frames = max(1, int(min_gap_seconds * fps))
    ordered = sorted(shots, key=lambda s: int(s.get('release_frame', s.get('start_frame', 0))))
    deduped = []
    for shot in ordered:
        release = int(shot.get('release_frame', shot.get('start_frame', 0)))
        duration = int(shot.get('end_frame', release)) - int(shot.get('start_frame', release))
        if not deduped:
            deduped.append(shot)
            continue
        prev = deduped[-1]
        prev_release = int(prev.get('release_frame', prev.get('start_frame', 0)))
        if release - prev_release < min_gap_frames:
            prev_duration = int(prev.get('end_frame', prev_release)) - int(prev.get('start_frame', prev_release))
            # Keep the longer clip as the representative shot.
            if duration > prev_duration:
                deduped[-1] = shot
                debug['replaced'] += 1
            else:
                debug['dropped'] += 1
            continue
        deduped.append(shot)

    debug['kept'] = len(deduped)
    return deduped, debug

def detect_rim_brightness_fallback_legacy(frame):
    """Brightness-based fallback to approximate rim position."""
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = frame.shape[:2]
        roi_top = int(height * 0.1)
        roi_bottom = int(height * 0.6)
        roi = gray[roi_top:roi_bottom, :]
        _, bright_mask = cv2.threshold(roi, 178, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        if area < 200 or area > 20000:
            return None
        (x, y), radius = cv2.minEnclosingCircle(largest_contour)
        y += roi_top
        if radius < 10 or radius > 150:
            return None
        return {
            'x': float(x),
            'y': float(y),
            'width': float(radius * 2.0),
            'height': float(radius * 2.0),
            'confidence': 0.2,
            'source': 'brightness'
        }
    except Exception:
        return None


def detect_rim(frame):
    """Detect rim position in a given frame."""
    try:
        detector = get_detection_model()
        rim = detector.detect_rim(frame)
        if rim and rim.get('confidence', 0.0) >= SHOTLAB_RIM_MIN_CONFIDENCE:
            return rim
        fallback = detect_rim_brightness_fallback(frame)
        if isinstance(fallback, tuple) and len(fallback) >= 4:
            found, x, y, radius = fallback[:4]
            if found:
                fallback = {
                    'x': float(x),
                    'y': float(y),
                    'width': float(radius * 2.0),
                    'height': float(radius * 2.0),
                    'confidence': 0.2,
                    'source': 'brightness'
                }
            else:
                fallback = None
        return fallback or rim
    except Exception as e:
        print(f"ShotLab rim detection error: {e}")
    return None

def sample_frames_at_indices(video_path, indices):
    cap = cv2.VideoCapture(video_path)
    frames = {}
    for idx in sorted(set(int(i) for i in indices if i is not None and i >= 0)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames[idx] = frame.copy()
    cap.release()
    return frames

def build_rim_sample_indices(total_frames, shot_attempts, fps, num_samples):
    if total_frames <= 0:
        return []
    indices = []
    if shot_attempts and fps:
        offsets = [
            0,
            int(0.25 * fps),
            int(0.5 * fps),
            int(0.9 * fps),
            -int(0.25 * fps)
        ]
        for shot in shot_attempts:
            release = int(shot.get('release_frame', shot.get('start_frame', 0)))
            for off in offsets:
                idx = release + off
                if 0 <= idx < total_frames:
                    indices.append(idx)
    if not indices:
        count = max(1, min(num_samples, total_frames))
        indices = np.linspace(0, total_frames - 1, count, dtype=int).tolist()
    if len(indices) > num_samples:
        step = max(1, len(indices) // num_samples)
        indices = indices[::step][:num_samples]
    return indices

def detect_rim_multi(video_path, shot_attempts, fps, num_samples=SHOTLAB_CALIBRATION_SAMPLES):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    indices = build_rim_sample_indices(total_frames, shot_attempts, fps, num_samples)
    frames = sample_frames_at_indices(video_path, indices)

    best = None
    for idx, frame in frames.items():
        rim = detect_rim(frame)
        confidence = rim.get('confidence', 0) if rim else 0
        score = confidence + (rim.get('width', 0) * rim.get('height', 0) / 10000.0 if rim else 0)
        if rim and (best is None or score > best['score']):
            best = {
                'frame_idx': idx,
                'rim': rim,
                'frame': frame,
                'score': score
            }

    preview_frame = best['frame'] if best else (next(iter(frames.values())) if frames else None)
    preview = encode_frame_base64(preview_frame) if preview_frame is not None else None
    preview_shape = preview_frame.shape if preview_frame is not None else None

    rim_position = None
    rim_confidence = 0.0
    rim_source = 'auto'
    if best and best['rim'].get('confidence', 0) >= SHOTLAB_RIM_MIN_CONFIDENCE:
        rim_position = dict(best['rim'])
        rim_confidence = rim_position.get('confidence', 0.0)
        rim_source = rim_position.get('source', 'auto')
    elif best:
        rim_position = None
        rim_confidence = best['rim'].get('confidence', 0.0)
        rim_source = best['rim'].get('source', 'auto')

    debug = {
        'samples': len(frames),
        'total_frames': total_frames,
        'best_frame': best['frame_idx'] if best else None,
        'best_confidence': rim_confidence,
        'rim_available': rim_position is not None
    }
    calibration = None
    if preview is not None and preview_shape is not None:
        h, w = preview_shape[:2]
        calibration = {
            'rim_frame': preview,
            'width': int(w),
            'height': int(h),
            'frame_idx': best['frame_idx'] if best else None
        }
        if rim_position is not None:
            calibration['rim_detected'] = {
                'x': rim_position['x'],
                'y': rim_position['y'],
                'width': rim_position.get('width', 0),
                'height': rim_position.get('height', 0)
            }

    return rim_position, debug, calibration, rim_source

def manual_rim_from_request(form, frame_shape):
    """Convert manual rim selection (normalized coords) into rim position."""
    if frame_shape is None:
        return None
    try:
        x_norm = form.get('rim_x_norm')
        y_norm = form.get('rim_y_norm')
        r_norm = form.get('rim_r_norm')
        if x_norm is None or y_norm is None:
            return None
        x_norm = float(x_norm)
        y_norm = float(y_norm)
        r_norm = float(r_norm) if r_norm is not None else 0.03
        h, w = frame_shape[:2]
        radius_px = max(8.0, r_norm * min(w, h))
        return {
            'x': float(x_norm * w),
            'y': float(y_norm * h),
            'width': float(radius_px * 2.0),
            'height': float(radius_px * 2.0),
            'confidence': 1.0,
            'source': 'manual'
        }
    except Exception:
        return None

def manual_net_zone_from_request(form, frame_shape):
    """Convert manual net zone selection (normalized coords) into pixel bounds."""
    if frame_shape is None or not form:
        return None
    try:
        x1_norm = form.get('net_x1_norm') or form.get('net_zone_x1_norm')
        y1_norm = form.get('net_y1_norm') or form.get('net_zone_y1_norm')
        x2_norm = form.get('net_x2_norm') or form.get('net_zone_x2_norm')
        y2_norm = form.get('net_y2_norm') or form.get('net_zone_y2_norm')
        if x1_norm is None or y1_norm is None or x2_norm is None or y2_norm is None:
            return None
        x1_norm = float(x1_norm)
        y1_norm = float(y1_norm)
        x2_norm = float(x2_norm)
        y2_norm = float(y2_norm)
        h, w = frame_shape[:2]
        x1_px = float(max(0.0, min(1.0, x1_norm)) * w)
        y1_px = float(max(0.0, min(1.0, y1_norm)) * h)
        x2_px = float(max(0.0, min(1.0, x2_norm)) * w)
        y2_px = float(max(0.0, min(1.0, y2_norm)) * h)
        left = min(x1_px, x2_px)
        right = max(x1_px, x2_px)
        top = min(y1_px, y2_px)
        bottom = max(y1_px, y2_px)
        if right - left < 4 or bottom - top < 4:
            return None
        return {
            'x1': left,
            'y1': top,
            'x2': right,
            'y2': bottom,
            'confidence': 1.0,
            'source': 'manual'
        }
    except Exception:
        return None

def normalize_net_zone(net_zone, frame_shape):
    """Normalize pixel net zone bounds to 0-1 for session storage."""
    if not net_zone or frame_shape is None:
        return None
    h, w = frame_shape[:2]
    if w <= 0 or h <= 0:
        return None
    x1 = float(net_zone.get('x1', 0))
    y1 = float(net_zone.get('y1', 0))
    x2 = float(net_zone.get('x2', 0))
    y2 = float(net_zone.get('y2', 0))
    return {
        'x1_norm': max(0.0, min(1.0, x1 / w)),
        'y1_norm': max(0.0, min(1.0, y1 / h)),
        'x2_norm': max(0.0, min(1.0, x2 / w)),
        'y2_norm': max(0.0, min(1.0, y2 / h))
    }

def normalize_rim_zone(rim_zone, frame_shape):
    """Normalize pixel rim zone (x,y,width,height) to 0-1."""
    if not rim_zone or frame_shape is None:
        return None
    h, w = frame_shape[:2]
    if w <= 0 or h <= 0:
        return None
    x = float(rim_zone.get('x', 0))
    y = float(rim_zone.get('y', 0))
    width = float(rim_zone.get('width', 0))
    height = float(rim_zone.get('height', 0))
    return {
        'x_norm': max(0.0, min(1.0, x / w)),
        'y_norm': max(0.0, min(1.0, y / h)),
        'width_norm': max(0.0, min(1.0, width / w)),
        'height_norm': max(0.0, min(1.0, height / h)),
        'confidence': rim_zone.get('confidence'),
        'method': rim_zone.get('method')
    }

def denormalize_rim_zone(rim_zone_norm, frame_shape):
    """Convert normalized rim zone to pixel bounds (top-left, width/height)."""
    if not rim_zone_norm or frame_shape is None:
        return None
    h, w = frame_shape[:2]
    if w <= 0 or h <= 0:
        return None
    x = float(rim_zone_norm.get('x_norm', rim_zone_norm.get('x', 0))) * (w if rim_zone_norm.get('x_norm') is not None else 1)
    y = float(rim_zone_norm.get('y_norm', rim_zone_norm.get('y', 0))) * (h if rim_zone_norm.get('y_norm') is not None else 1)
    width = float(rim_zone_norm.get('width_norm', rim_zone_norm.get('width', 0))) * (w if rim_zone_norm.get('width_norm') is not None else 1)
    height = float(rim_zone_norm.get('height_norm', rim_zone_norm.get('height', 0))) * (h if rim_zone_norm.get('height_norm') is not None else 1)
    return {
        'x': x,
        'y': y,
        'width': width,
        'height': height,
        'confidence': rim_zone_norm.get('confidence'),
        'method': rim_zone_norm.get('method')
    }

def denormalize_net_zone(net_zone_norm, frame_shape):
    """Convert normalized net zone bounds into pixel bounds."""
    if not net_zone_norm or frame_shape is None:
        return None
    h, w = frame_shape[:2]
    if w <= 0 or h <= 0:
        return None
    x1 = float(net_zone_norm.get('x1_norm', net_zone_norm.get('x1', 0)))
    y1 = float(net_zone_norm.get('y1_norm', net_zone_norm.get('y1', 0)))
    x2 = float(net_zone_norm.get('x2_norm', net_zone_norm.get('x2', 0)))
    y2 = float(net_zone_norm.get('y2_norm', net_zone_norm.get('y2', 0)))
    if max(x1, y1, x2, y2) > 1.0:
        left = min(x1, x2)
        right = max(x1, x2)
        top = min(y1, y2)
        bottom = max(y1, y2)
        return {'x1': left, 'y1': top, 'x2': right, 'y2': bottom}
    left = min(x1, x2) * w
    right = max(x1, x2) * w
    top = min(y1, y2) * h
    bottom = max(y1, y2) * h
    return {'x1': left, 'y1': top, 'x2': right, 'y2': bottom}

def build_net_zone_from_rim(rim_position, frame_shape):
    """Derive a net zone rectangle from a detected rim."""
    if rim_position is None or frame_shape is None:
        return None
    h, w = frame_shape[:2]
    rim_x = float(rim_position.get('x', 0))
    rim_y = float(rim_position.get('y', 0))
    rim_w = float(rim_position.get('width', 0) or 0)
    rim_h = float(rim_position.get('height', 0) or 0)
    rim_radius_x = rim_w / 2.0 if rim_w else 20.0
    rim_radius_y = rim_h / 2.0 if rim_h else 18.0

    left = rim_x - rim_radius_x * 1.4
    right = rim_x + rim_radius_x * 1.4
    top = rim_y - rim_radius_y * 0.15
    bottom = rim_y + rim_radius_y * 4.2

    left = max(0.0, min(left, w - 1))
    right = max(0.0, min(right, w - 1))
    top = max(0.0, min(top, h - 1))
    bottom = max(0.0, min(bottom, h - 1))
    if right - left < 4 or bottom - top < 4:
        return None
    return {'x1': left, 'y1': top, 'x2': right, 'y2': bottom, 'source': 'rim_auto'}

def rim_position_to_zone(rim_position):
    """Convert rim center/size into a top-left rim box."""
    if rim_position is None:
        return None
    x = float(rim_position.get('x', 0))
    y = float(rim_position.get('y', 0))
    width = float(rim_position.get('width', 0) or 0)
    height = float(rim_position.get('height', 0) or 0)
    if width <= 0 or height <= 0:
        return None
    return {
        'x': x - width / 2.0,
        'y': y - height / 2.0,
        'width': width,
        'height': height,
        'confidence': rim_position.get('confidence'),
        'method': rim_position.get('source')
    }

def rim_zone_to_position(rim_zone):
    """Convert rim box into center-based rim position."""
    if rim_zone is None:
        return None
    x = float(rim_zone.get('x', 0))
    y = float(rim_zone.get('y', 0))
    width = float(rim_zone.get('width', 0) or 0)
    height = float(rim_zone.get('height', 0) or 0)
    if width <= 0 or height <= 0:
        return None
    return {
        'x': x + width / 2.0,
        'y': y + height / 2.0,
        'width': width,
        'height': height,
        'confidence': rim_zone.get('confidence'),
        'source': rim_zone.get('method', 'manual')
    }

def rim_zone_from_net_zone(net_zone):
    """Approximate rim box from the top of the net zone."""
    if not net_zone:
        return None
    left = float(net_zone.get('x1', 0))
    right = float(net_zone.get('x2', 0))
    top = float(net_zone.get('y1', 0))
    bottom = float(net_zone.get('y2', 0))
    if right < left:
        left, right = right, left
    if bottom < top:
        top, bottom = bottom, top
    zone_width = max(1.0, right - left)
    zone_height = max(1.0, bottom - top)
    rim_width = max(4.0, zone_width * SHOTLAB_RIM_FALLBACK_WIDTH_RATIO)
    rim_height = max(3.0, zone_width * SHOTLAB_RIM_FALLBACK_HEIGHT_RATIO)
    center_x = (left + right) / 2.0
    rim_x = center_x - rim_width / 2.0
    rim_y = top - rim_height * SHOTLAB_RIM_FALLBACK_Y_OFFSET_RATIO
    return {
        'x': rim_x,
        'y': rim_y,
        'width': rim_width,
        'height': rim_height,
        'confidence': 0.2,
        'method': 'net_zone_fallback'
    }

def interpolate_ball_tracks(points, max_gap=6):
    """Fill short gaps in ball tracks to smooth make/miss inference."""
    if not points:
        return []
    ordered = sorted(points, key=lambda t: t['frame'])
    filled = [ordered[0]]
    for curr, nxt in zip(ordered, ordered[1:]):
        gap = int(nxt['frame'] - curr['frame'])
        if gap > 1 and gap <= max_gap:
            for step in range(1, gap):
                t = step / gap
                filled.append({
                    'frame': int(curr['frame'] + step),
                    'x': curr['x'] + t * (nxt['x'] - curr['x']),
                    'y': curr['y'] + t * (nxt['y'] - curr['y']),
                    'width': (curr.get('width') or 0) + t * ((nxt.get('width') or 0) - (curr.get('width') or 0)),
                    'height': (curr.get('height') or 0) + t * ((nxt.get('height') or 0) - (curr.get('height') or 0))
                })
        filled.append(nxt)
    return filled

def analyze_shot_outcome_with_debug(ball_tracks, rim_position, shot_frame_start, shot_frame_end):
    """Determine make/miss based on ball trajectory and provide debug info."""
    if not ball_tracks:
        return 'unknown', {'reason': 'no_ball_tracks', 'trajectory_points': 0}
    if not rim_position:
        return 'unknown', {'reason': 'no_rim_position', 'trajectory_points': 0}

    trajectory = [
        track for track in ball_tracks
        if shot_frame_start <= track['frame'] <= shot_frame_end
    ]
    if len(trajectory) < 2:
        return 'unknown', {'reason': 'insufficient_ball_points', 'trajectory_points': len(trajectory)}

    ordered = interpolate_ball_tracks(trajectory)

    rim_center_x = rim_position['x']
    rim_center_y = rim_position['y']
    rim_width = rim_position.get('width', 0)
    rim_height = rim_position.get('height', 0)
    rim_radius_x = rim_width / 2.0 if rim_width else 20.0
    rim_radius_y = rim_height / 2.0 if rim_height else 18.0

    avg_ball_radius = None
    if trajectory:
        sizes = [
            (pt.get('width') or 0) / 2.0
            for pt in trajectory
            if pt.get('width') is not None
        ]
        if sizes:
            avg_ball_radius = float(np.median(np.array(sizes, dtype=np.float32)))
    if avg_ball_radius is None or avg_ball_radius <= 0:
        avg_ball_radius = 6.0

    x_tolerance = rim_radius_x * 0.9 + avg_ball_radius * 0.5
    y_margin = max(4.0, rim_radius_y * 0.2)
    inner_x = rim_radius_x * 0.85 + avg_ball_radius * 0.4
    inner_y = rim_radius_y * 0.85 + avg_ball_radius * 0.4

    saw_above = False
    saw_below = False
    entered = False
    entry_frame = None
    exited_below = False

    for pt in ordered:
        if pt['y'] < rim_center_y - y_margin:
            saw_above = True
        if pt['y'] > rim_center_y + y_margin:
            saw_below = True
        inside = (
            abs(pt['x'] - rim_center_x) <= inner_x and
            abs(pt['y'] - rim_center_y) <= inner_y
        )
        if inside and saw_above:
            entered = True
            entry_frame = pt['frame']
        if entered and pt['y'] > rim_center_y + y_margin and abs(pt['x'] - rim_center_x) <= x_tolerance:
            if entry_frame is None or pt['frame'] > entry_frame:
                exited_below = True
                break

    if entered and exited_below:
        return 'make', {
            'reason': 'ball_entered_and_exited_below',
            'trajectory_points': len(ordered)
        }

    # Fallback make: clear center-line crossing while descending.
    if saw_above and saw_below:
        for i in range(len(ordered) - 1):
            curr = ordered[i]
            next_pt = ordered[i + 1]
            dy = next_pt['y'] - curr['y']
            if dy <= 0:
                continue
            if curr['y'] <= rim_center_y - y_margin and next_pt['y'] >= rim_center_y + y_margin:
                t = (rim_center_y - curr['y']) / dy if dy != 0 else 0.0
                x_at = curr['x'] + t * (next_pt['x'] - curr['x'])
                if abs(x_at - rim_center_x) <= x_tolerance * 1.15:
                    return 'make', {
                        'reason': 'ball_crossed_center_descending',
                        'trajectory_points': len(ordered)
                    }

    # Anything that doesn't show a clear enter+exit below is treated as miss.
    return 'miss', {'reason': 'no_clear_make_signal', 'trajectory_points': len(ordered)}

def analyze_shot_outcome_net_zone_with_debug(ball_tracks, net_zone, shot_frame_start, shot_frame_end):
    """Determine make/miss using a net zone rectangle with debug info."""
    if not ball_tracks:
        return 'unknown', {'reason': 'no_ball_tracks', 'trajectory_points': 0}
    if not net_zone:
        return 'unknown', {'reason': 'no_net_zone', 'trajectory_points': 0}

    trajectory = [
        track for track in ball_tracks
        if shot_frame_start <= track['frame'] <= shot_frame_end
    ]
    if len(trajectory) < 2:
        return 'unknown', {'reason': 'insufficient_ball_points', 'trajectory_points': len(trajectory)}

    ordered = interpolate_ball_tracks(trajectory)

    left = float(net_zone.get('x1', 0))
    right = float(net_zone.get('x2', 0))
    top = float(net_zone.get('y1', 0))
    bottom = float(net_zone.get('y2', 0))
    if right < left:
        left, right = right, left
    if bottom < top:
        top, bottom = bottom, top

    zone_width = max(1.0, right - left)
    zone_height = max(1.0, bottom - top)
    pad_x = max(SHOTLAB_NET_ZONE_PAD_MIN_PX, zone_width * SHOTLAB_NET_ZONE_PAD_X)
    pad_y = max(SHOTLAB_NET_ZONE_PAD_MIN_PX, zone_height * SHOTLAB_NET_ZONE_PAD_Y)
    left -= pad_x
    right += pad_x
    top -= pad_y * 0.5
    bottom += pad_y
    zone_width = max(1.0, right - left)
    zone_height = max(1.0, bottom - top)
    zone_center_x = (left + right) / 2.0
    rim_y = top
    net_bottom_y = bottom

    entered_from_top = False
    exited_from_bottom = False
    entered_sideways = False
    max_depth_in_zone = 0.0
    frames_in_zone = 0
    frames_below_rim = 0
    in_zone_x_positions = []

    for i, ball in enumerate(ordered):
        x = float(ball.get('x', 0))
        y = float(ball.get('y', 0))
        in_zone_horizontally = left <= x <= right
        in_zone_vertically = top <= y <= bottom
        in_zone = in_zone_horizontally and in_zone_vertically

        if in_zone:
            frames_in_zone += 1
            in_zone_x_positions.append(x)
            depth = y - rim_y
            if depth > max_depth_in_zone:
                max_depth_in_zone = depth

            if i > 0:
                prev_ball = ordered[i - 1]
                if prev_ball['y'] < rim_y and y >= rim_y and in_zone_horizontally:
                    entered_from_top = True
                if prev_ball['y'] < net_bottom_y and y >= net_bottom_y and in_zone_horizontally:
                    exited_from_bottom = True

        if y > rim_y:
            frames_below_rim += 1

        if i > 0 and in_zone_vertically and not in_zone_horizontally:
            prev_ball = ordered[i - 1]
            if abs(prev_ball['x'] - zone_center_x) > zone_width * 0.6:
                entered_sideways = True

    make_score = 0.0
    miss_score = 0.0

    if entered_from_top and exited_from_bottom:
        make_score += 0.7
        if in_zone_x_positions:
            avg_x_in_zone = float(np.mean(np.array(in_zone_x_positions, dtype=np.float32)))
            if abs(avg_x_in_zone - zone_center_x) < zone_width * 0.3:
                make_score += 0.2
    elif entered_from_top and max_depth_in_zone > zone_height * 0.5:
        make_score += 0.6

    if frames_in_zone >= 5:
        make_score += 0.3
    elif frames_in_zone >= 3:
        make_score += 0.2

    if frames_below_rim > 5 and frames_in_zone == 0:
        miss_score += 0.6

    if entered_sideways:
        miss_score += 0.4

    closest_approach = min((abs(float(b.get('x', 0)) - zone_center_x) for b in ordered), default=999.0)
    if closest_approach < zone_width * 1.5 and frames_in_zone == 0:
        miss_score += 0.5

    near_rim_points = [b for b in ordered if abs(float(b.get('y', 0)) - rim_y) < zone_width]
    if len(near_rim_points) >= 2:
        y_positions = [float(b.get('y', 0)) for b in near_rim_points]
        descending = all(y_positions[i] < y_positions[i + 1] for i in range(len(y_positions) - 1))
        if descending and frames_in_zone > 0:
            make_score += 0.2
        elif descending and frames_in_zone == 0:
            miss_score += 0.3

    outcome = 'unknown'
    confidence = max(make_score, miss_score)
    if make_score > 0.7:
        outcome = 'make'
        confidence = min(0.95, make_score)
    elif make_score > 0.5 and make_score > miss_score * 1.3:
        outcome = 'make'
        confidence = make_score * 0.8
    elif miss_score > 0.6:
        outcome = 'miss'
        confidence = min(0.9, miss_score)
    elif miss_score > 0.4 and miss_score > make_score * 1.3:
        outcome = 'miss'
        confidence = miss_score * 0.8
    else:
        if frames_in_zone > 0 and entered_from_top:
            outcome = 'make'
            confidence = max(confidence, 0.4)
        elif frames_below_rim > 5:
            outcome = 'miss'
            confidence = max(confidence, 0.4)

    if outcome == 'make':
        if entered_from_top and exited_from_bottom:
            reason = 'net_zone_enter_exit'
        elif entered_from_top and max_depth_in_zone > zone_height * 0.5:
            reason = 'net_zone_deep_entry'
        elif frames_in_zone >= 3:
            reason = 'net_zone_in_zone'
        else:
            reason = 'net_zone_weak_make'
    elif outcome == 'miss':
        if frames_below_rim > 5 and frames_in_zone == 0:
            reason = 'net_zone_missed_below'
        elif entered_sideways:
            reason = 'net_zone_side_entry'
        elif closest_approach < zone_width * 1.5 and frames_in_zone == 0:
            reason = 'net_zone_close_miss'
        else:
            reason = 'net_zone_no_clear_make'
    else:
        reason = 'net_zone_weak_signal'

    return outcome, {
        'reason': reason,
        'trajectory_points': len(ordered),
        'confidence': float(max(0.0, min(0.95, confidence))),
        'frames_in_zone': int(frames_in_zone),
        'entered_from_top': bool(entered_from_top),
        'exited_from_bottom': bool(exited_from_bottom),
        'closest_approach': float(closest_approach),
        'zone_width': float(zone_width),
        'zone_height': float(zone_height),
        'pad_x': float(pad_x),
        'pad_y': float(pad_y)
    }

def analyze_shot_outcome(ball_tracks, rim_position, shot_frame_start, shot_frame_end):
    outcome, _ = analyze_shot_outcome_with_debug(ball_tracks, rim_position, shot_frame_start, shot_frame_end)
    return outcome

def fetch_frames_by_index(video_path, frame_indices):
    """Fetch specific frames from a video in ascending order."""
    if not frame_indices:
        return {}
    cap = cv2.VideoCapture(video_path)
    frames = {}
    targets = sorted(set(frame_indices))
    target_set = set(targets)
    current_idx = 0
    target_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if current_idx in target_set:
            frames[current_idx] = frame.copy()
            target_idx += 1
            if target_idx >= len(targets):
                break
        current_idx += 1

    cap.release()
    return frames

def save_rejected_shot_debug(video_path, dropped_shots):
    if not video_path or not dropped_shots:
        return
    try:
        debug_dir = project_root / 'debug' / 'rejected_shots'
        debug_dir.mkdir(parents=True, exist_ok=True)
        indices = [
            int(s.get('release_frame', 0))
            for s in dropped_shots
            if s.get('release_frame') is not None
        ]
        frames = fetch_frames_by_index(video_path, indices)
        for idx, shot in enumerate(dropped_shots[:20], start=1):
            frame_idx = int(shot.get('release_frame', 0))
            frame = frames.get(frame_idx)
            if frame is None:
                continue
            reason = shot.get('reason', 'unknown')
            label = f"REJECTED: {reason}"
            cv2.putText(
                frame,
                label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2
            )
            out_path = debug_dir / f"shot_{idx}_frame_{frame_idx}_{reason}.jpg"
            cv2.imwrite(str(out_path), frame)
            print(f"Saved rejected shot debug: {out_path}")
    except Exception as exc:
        print(f"Rejected shot debug save failed: {exc}")

def register_shotlab_session(video_path, fps, shot_attempts, rim_position=None, net_zone=None, ball_tracks=None):
    """Register a session so we can serve per-shot clips on demand."""
    session_id = uuid.uuid4().hex[:12]
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
    except Exception:
        total_frames = 0
    shotlab_sessions[session_id] = {
        'video_path': video_path,
        'fps': float(fps or 0.0),
        'shots': shot_attempts,
        'total_frames': total_frames,
        'rim_position': rim_position,
        'net_zone': net_zone,
        'ball_tracks': ball_tracks,
        'ball_tracks_by_frame': None,
        'created_at': time.time()
    }
    _save_shotlab_session(session_id, shotlab_sessions[session_id])
    return session_id

def extract_shot_clip(session_id, shot_index):
    """Extract (or reuse) a short clip around a detected shot."""
    session = shotlab_sessions.get(session_id)
    if session is None:
        session = _load_shotlab_session(session_id)
        if session is not None:
            shotlab_sessions[session_id] = session
    if session is None:
        raise ValueError('Invalid session_id')
    shots = session.get('shots') or []
    if shot_index < 0 or shot_index >= len(shots):
        raise ValueError('Invalid shot_index')

    video_path = session['video_path']
    if video_path and not os.path.exists(video_path):
        alt_path = os.path.join(str(project_root), video_path)
        if os.path.exists(alt_path):
            video_path = alt_path
        else:
            alt_path = os.path.join(os.path.dirname(__file__), video_path)
            if os.path.exists(alt_path):
                video_path = alt_path
    if not video_path or not os.path.exists(video_path):
        raise ValueError(f"Video file not found for session: {session.get('video_path')}")
    fps = session.get('fps') or 30.0
    shot = shots[shot_index]
    before_frames = max(1, int(SHOTLAB_CLIP_BEFORE_SECONDS * fps))
    after_frames = max(1, int(SHOTLAB_CLIP_AFTER_SECONDS * fps))
    release_frame = int(shot.get('release_frame', shot.get('start_frame', 0)))
    start_frame = max(0, release_frame - before_frames)
    end_frame = release_frame + after_frames

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or session.get('total_frames') or 0)
    if total_frames > 0:
        end_frame = min(end_frame, total_frames - 1)

    clip_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'shotlab_clips')
    os.makedirs(clip_dir, exist_ok=True)
    clip_path = os.path.join(clip_dir, f'{session_id}_shot{shot_index + 1}.mp4')
    if os.path.exists(clip_path):
        cap.release()
        return clip_path

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    out_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError('Unable to read video dimensions')

    out_width, out_height = width, height
    scale = 1.0
    if SHOTLAB_CLIP_MAX_DIM and SHOTLAB_CLIP_MAX_DIM > 0:
        max_dim = max(width, height)
        if max_dim > SHOTLAB_CLIP_MAX_DIM:
            scale = SHOTLAB_CLIP_MAX_DIM / float(max_dim)
            out_width = max(2, int(width * scale))
            out_height = max(2, int(height * scale))
            # Many codecs prefer even dimensions.
            if out_width % 2 == 1:
                out_width -= 1
            if out_height % 2 == 1:
                out_height -= 1

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(clip_path, fourcc, out_fps, (out_width, out_height))
    if not writer.isOpened():
        cap.release()
        raise ValueError('Unable to create clip writer')

    rim_position = session.get('rim_position') if SHOTLAB_CLIP_OVERLAY else None
    net_zone = session.get('net_zone') if SHOTLAB_CLIP_OVERLAY else None
    ball_tracks = session.get('ball_tracks') if SHOTLAB_CLIP_OVERLAY else None
    ball_map = None
    if SHOTLAB_CLIP_OVERLAY and ball_tracks:
        ball_map = session.get('ball_tracks_by_frame')
        if ball_map is None:
            ball_map = {}
            for track in ball_tracks:
                frame_id = int(track.get('frame', -1))
                if frame_id < 0:
                    continue
                existing = ball_map.get(frame_id)
                if existing is None:
                    ball_map[frame_id] = track
                else:
                    conf_new = track.get('confidence', 0) or 0
                    conf_old = existing.get('confidence', 0) or 0
                    if conf_new >= conf_old:
                        ball_map[frame_id] = track
            session['ball_tracks_by_frame'] = ball_map

    trail = []
    trail_max = max(1, int(SHOTLAB_CLIP_TRAIL_FRAMES))

    current = start_frame
    while current <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, (out_width, out_height), interpolation=cv2.INTER_AREA)

        if SHOTLAB_CLIP_OVERLAY:
            if net_zone is not None:
                x1 = int(net_zone.get('x1', 0) * scale)
                y1 = int(net_zone.get('y1', 0) * scale)
                x2 = int(net_zone.get('x2', 0) * scale)
                y2 = int(net_zone.get('y2', 0) * scale)
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 220, 80), 2)
            if rim_position is not None:
                rim_x = int(rim_position.get('x', 0) * scale)
                rim_y = int(rim_position.get('y', 0) * scale)
                rim_w = int((rim_position.get('width', 0) or 0) * scale)
                rim_h = int((rim_position.get('height', 0) or 0) * scale)
                if rim_w > 0 and rim_h > 0:
                    cv2.ellipse(frame, (rim_x, rim_y), (max(1, rim_w // 2), max(1, rim_h // 2)), 0, 0, 360, (0, 255, 255), 2)
                else:
                    cv2.circle(frame, (rim_x, rim_y), max(6, int(10 * scale)), (0, 255, 255), 2)
            if ball_map is not None:
                track = ball_map.get(current)
                if track is not None:
                    bx = int(track.get('x', 0) * scale)
                    by = int(track.get('y', 0) * scale)
                    trail.append((bx, by))
                    if len(trail) > trail_max:
                        trail.pop(0)
                if len(trail) >= 2:
                    for i in range(1, len(trail)):
                        cv2.line(frame, trail[i - 1], trail[i], (0, 200, 255), 2)
                if trail:
                    cv2.circle(frame, trail[-1], max(3, int(6 * scale)), (255, 80, 80), -1)

        writer.write(frame)
        current += 1

    writer.release()
    cap.release()
    return clip_path

def pre_generate_shot_clips(session_id):
    """Pre-generate all shot clips so replay clicks are fast."""
    session = shotlab_sessions.get(session_id)
    if session is None:
        return
    shots = session.get('shots') or []
    for idx in range(len(shots)):
        try:
            extract_shot_clip(session_id, idx)
        except Exception as e:
            print(f"ShotLab clip pregen error (shot {idx + 1}): {e}")

def pre_generate_shot_clips_async(session_id):
    if not session_id:
        return
    thread = threading.Thread(target=pre_generate_shot_clips, args=(session_id,), daemon=True)
    thread.start()

# ====================== API ENDPOINTS ======================

@app.route('/')
def index():
    """Serve the landing page from project root"""
    return send_from_directory(str(project_root), 'index.html')

@app.route('/tool')
@app.route('/tool/')
def tool_index():
    """Serve the ShotSync application"""
    # Serve index.html from the tool directory
    tool_dir = Path(__file__).parent
    return send_from_directory(str(tool_dir), 'index.html')

@app.route('/tool/<path:filename>')
def tool_static(filename):
    """Serve static files for the tool"""
    # Serve files from the tool directory (style.css, app.js, etc.)
    tool_dir = Path(__file__).parent
    # First try tool directory, then try static subdirectory
    file_path = tool_dir / filename
    if file_path.exists():
        return send_from_directory(str(tool_dir), filename)
    # Fallback to static subdirectory
    static_dir = tool_dir / 'static'
    if (static_dir / filename).exists():
        return send_from_directory(str(static_dir), filename)
    from flask import abort
    abort(404)

@app.route('/shotlab')
@app.route('/shotlab/')
def shotlab_index():
    """Serve the ShotLab page."""
    shotlab_dir = project_root / 'shotlab'
    return send_from_directory(str(shotlab_dir), 'index.html')

@app.route('/shotlab/<path:filename>')
def shotlab_static(filename):
    """Serve static files for ShotLab."""
    shotlab_dir = project_root / 'shotlab'
    file_path = shotlab_dir / filename
    if file_path.exists():
        return send_from_directory(str(shotlab_dir), filename)
    from flask import abort
    abort(404)

@app.route('/api/process_shot', methods=['POST'])
def process_shot():
    """Process a single shot (benchmark or user) from video frames."""
    try:
        data = request.json
        frames_data = data.get('frames', [])
        
        if not frames_data:
            return jsonify({'error': 'No frames provided'}), 400
        
        shot_angles, landmark_frames = process_video_frames(frames_data)
        
        return jsonify({
            'success': True,
            'shot_angles': shot_angles,
            'landmark_frames': landmark_frames
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/compare_shots', methods=['POST'])
def compare_shots():
    """Compare benchmark and user shots."""
    try:
        data = request.json
        benchmark_data = data.get('benchmark', {})
        user_data = data.get('user', {})
        
        bench_angles = benchmark_data.get('shot_angles', [])
        user_angles = user_data.get('shot_angles', [])
        
        if not bench_angles or not user_angles:
            return jsonify({'error': 'Missing shot data'}), 400
        
        # Extract form series
        bench_times, bench_form = extract_form_series(bench_angles)
        user_times, user_form = extract_form_series(user_angles)
        
        if len(bench_form) < 2 or len(user_form) < 2:
            return jsonify({'error': 'Insufficient data for comparison'}), 400
        
        # Run DTW
        if not DTW_AVAILABLE:
            return jsonify({'error': 'fastdtw library not available. Install with: pip install fastdtw'}), 500
        
        dist, path = fastdtw(bench_form.reshape(-1,1), user_form.reshape(-1,1), dist=euclidean)
        
        # Compute closeness
        user_closeness = compute_user_closeness(bench_form, user_form, path)
        
        # Generate feedback
        feedback = generate_feedback(bench_angles, user_angles, bench_times, user_times, user_closeness)
        
        # Key events
        def key_events(times):
            if len(times) == 0:
                return []
            idxs = [0, len(times)//3, len(times)//2, (2*len(times))//3, len(times)-1]
            names = ["Start", "Ball Set", "Elbow Above Shoulder", "Release", "Follow Through"]
            return [{'name': names[k], 'time': float(times[idxs[k]])} for k in range(len(idxs))]
        
        bench_events = key_events(bench_times)
        user_events = key_events(user_times)
        
        # Align times
        if bench_events and user_events:
            start_offset = bench_events[0]['time'] - user_events[0]['time']
            user_times_aligned = (user_times + start_offset).tolist()
        else:
            user_times_aligned = user_times.tolist()
        
        return jsonify({
            'success': True,
            'dtw_distance': float(dist),
            'user_closeness': user_closeness.tolist(),
            'bench_times': bench_times.tolist(),
            'user_times': user_times_aligned,
            'bench_events': bench_events,
            'user_events': user_events,
            'feedback': feedback,
            'benchmark_landmarks': benchmark_data.get('landmark_frames', []),
            'user_landmarks': user_data.get('landmark_frames', [])
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/shotlab_status')
def shotlab_status_endpoint():
    """Get current ShotLab processing status."""
    return jsonify(shotlab_status)

@app.route('/api/shotlab_build')
def shotlab_build_endpoint():
    """Return build identifier to confirm the running backend."""
    return jsonify({'build_id': shotlab_build_id})

@app.route('/api/test_ball_detection', methods=['POST'])
def test_ball_detection():
    """Debug endpoint to test ball detection on a single frame."""
    video_path = session.get('shotlab_video_path')
    if not video_path or not os.path.exists(video_path):
        return jsonify({'error': 'No video uploaded'}), 400

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    middle_frame_idx = total_frames // 2 if total_frames > 0 else 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return jsonify({'error': 'Could not read frame'}), 400

    detector = get_detection_model()
    if detector.model is None:
        return jsonify({'error': 'No detection model loaded'}), 500

    try:
        if detector.model_type == 'roboflow':
            return jsonify({'error': 'Roboflow model active; switch to local model for this test'}), 400

        results = detector.model.predict(
            frame,
            imgsz=Config.BALL_IMG_SIZE,
            conf=0.01,
            iou=Config.BALL_IOU,
            classes=None,
            device=detector.device,
            verbose=True
        )
        detections = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                cls_id = int(box.cls)
                cls_name = detector.model.names.get(cls_id, 'unknown') if hasattr(detector.model, 'names') else 'unknown'
                detections.append({
                    'class_id': cls_id,
                    'class_name': cls_name,
                    'confidence': float(box.conf),
                    'bbox': box.xyxy[0].tolist()
                })

        basketball_count = len([d for d in detections if d['class_name'] == 'basketball' or d['class_id'] == 0])

        return jsonify({
            'success': True,
            'model_path': detector.model_path,
            'model_label': detector.model_label,
            'model_classes': detector.model.names if hasattr(detector.model, 'names') else {},
            'frame_shape': list(frame.shape),
            'frame_index': middle_frame_idx,
            'device': detector.device,
            'total_detections': len(detections),
            'basketball_detections': basketball_count,
            'detections': detections[:10],
            'message': f"Found {basketball_count} basketball(s) out of {len(detections)} detections"
        })
    except Exception as exc:
        import traceback
        return jsonify({
            'success': False,
            'error': str(exc),
            'traceback': traceback.format_exc()
        }), 500

@app.route('/api/save_calibration', methods=['POST'])
def save_calibration():
    """Persist net zone calibration in the session."""
    try:
        data = request.json or {}
        source = data.get('source', 'manual')
        net_zone_norm = {
            'x1_norm': float(data.get('x1_norm', 0)),
            'y1_norm': float(data.get('y1_norm', 0)),
            'x2_norm': float(data.get('x2_norm', 0)),
            'y2_norm': float(data.get('y2_norm', 0))
        }
        session['net_zone'] = net_zone_norm
        session['net_zone_video_id'] = session.get('shotlab_video_id')
        session['net_zone_signature'] = session.get('shotlab_video_signature')

        rim_zone = data.get('rim_zone')
        if not rim_zone or (isinstance(rim_zone, dict) and rim_zone.get('auto_detect')):
            video_path = session.get('shotlab_video_path')
            if video_path and os.path.exists(video_path):
                cap = cv2.VideoCapture(video_path)
                ret, frame = cap.read()
                cap.release()
                if ret and frame is not None:
                    try:
                        model_path = get_detection_model().model_path or Config.BASKETBALL_MODEL
                        rim_model = YOLO(str(model_path))
                        results = rim_model.predict(
                            frame,
                            imgsz=Config.BALL_IMG_SIZE,
                            conf=0.30,
                            classes=[1],
                            verbose=False
                        )
                        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                            name_map = rim_model.names if hasattr(rim_model, 'names') else {}
                            rim_ids = [
                                idx for idx, name in name_map.items()
                                if isinstance(name, str) and any(key in name.lower() for key in ('rim', 'hoop', 'basket'))
                            ]
                            if rim_ids:
                                results = rim_model.predict(
                                    frame,
                                    imgsz=Config.BALL_IMG_SIZE,
                                    conf=0.30,
                                    classes=rim_ids,
                                    verbose=False
                                )
                        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                            confs = results[0].boxes.conf.cpu().numpy()
                            idx = int(np.argmax(confs))
                            x1, y1, x2, y2 = results[0].boxes.xyxy[idx].cpu().numpy()
                            rim_zone = {
                                'x': float(x1),
                                'y': float(y1),
                                'width': float(x2 - x1),
                                'height': float(y2 - y1),
                                'confidence': float(confs[idx]),
                                'method': 'auto'
                            }
                            print(f"✅ Auto-detected rim: conf={rim_zone['confidence']:.2f}")
                    except Exception as exc:
                        print(f"⚠️  Auto rim detection failed: {exc}")

        if rim_zone:
            rim_norm = normalize_rim_zone(rim_zone, (frame.shape if 'frame' in locals() and frame is not None else None))
            session['rim_zone'] = rim_norm if rim_norm else rim_zone
            session['rim_zone_video_id'] = session.get('shotlab_video_id')
            session['rim_zone_signature'] = session.get('shotlab_video_signature')
        else:
            session.pop('rim_zone', None)
        session.modified = True
        if SHOTLAB_DEBUG_CALIBRATION:
            print("\n=== CALIBRATION SAVED ===")
            print(f"Net zone: {net_zone_norm}")
            print(f"Rim zone: {session.get('rim_zone')}")
            print(f"Session video id: {session.get('shotlab_video_id')}")
            print(f"Session signature: {session.get('shotlab_video_signature')}")
            print(f"Session keys: {list(session.keys())}")
        storage = get_training_storage() if session.get('shotlab_collect_training', True) else None
        if storage:
            annotation = {
                'type': 'net_zone_calibration',
                'source': source,
                'video_id': session.get('shotlab_video_id'),
                'net_zone': net_zone_norm,
                'auto_confidence': data.get('auto_confidence'),
                'auto_net_zone': data.get('auto_net_zone'),
                'note': 'User confirmed net zone calibration.'
            }
            storage.save_manual_annotation(annotation)
        return jsonify({
            'success': True,
            'rim_detected': rim_zone is not None,
            'rim_confidence': rim_zone.get('confidence', 0) if rim_zone else 0
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/save_court_calibration', methods=['POST'])
def save_court_calibration():
    """Persist court calibration points in the session."""
    try:
        data = request.json or {}
        source = data.get('source', 'manual')
        landmarks = data.get('landmarks')
        if isinstance(landmarks, dict):
            normalized = {}
            for name, payload in landmarks.items():
                if not isinstance(payload, dict):
                    continue
                normalized[name] = {
                    'x_norm': float(payload.get('x_norm', 0)),
                    'y_norm': float(payload.get('y_norm', 0))
                }
            required = ['basket', 'free_throw', 'left_wing', 'right_wing']
            missing = [name for name in required if name not in normalized]
            has_baseline = 'baseline_left' in normalized or 'baseline_right' in normalized
            if len(normalized) < 5 or missing or not has_baseline:
                error_parts = []
                if missing:
                    error_parts.append(f"Missing required landmarks: {', '.join(missing)}")
                if not has_baseline:
                    error_parts.append("Add at least one baseline corner")
                return jsonify({'success': False, 'error': '; '.join(error_parts) or 'Invalid court landmarks'}), 400
            session['court_landmarks'] = normalized
            session['court_calibration_video_id'] = session.get('shotlab_video_id')
            session['court_calibration_signature'] = session.get('shotlab_video_signature')
            session.pop('court_points', None)
        else:
            points = data.get('points')
            if not isinstance(points, list) or len(points) < 4:
                return jsonify({'success': False, 'error': 'Invalid court points'}), 400
            normalized = []
            for pt in points[:4]:
                normalized.append({
                    'x_norm': float(pt.get('x_norm', 0)),
                    'y_norm': float(pt.get('y_norm', 0))
                })
            session['court_points'] = normalized
            session['court_calibration_video_id'] = session.get('shotlab_video_id')
            session['court_calibration_signature'] = session.get('shotlab_video_signature')
            session.pop('court_landmarks', None)
        session.modified = True
        if SHOTLAB_DEBUG_CALIBRATION:
            print("\n=== COURT CALIBRATION SAVED ===")
            print(f"Source: {source}")
            if isinstance(landmarks, dict):
                print(f"Landmarks: {list(normalized.keys())}")
            else:
                print(f"Points: {len(normalized)}")
            print(f"Session video id: {session.get('shotlab_video_id')}")
            print(f"Session signature: {session.get('shotlab_video_signature')}")
            print(f"Session keys: {list(session.keys())}")
        storage = get_training_storage() if session.get('shotlab_collect_training', True) else None
        if storage:
            annotation = {
                'type': 'court_landmarks' if isinstance(landmarks, dict) else 'court_calibration',
                'source': source,
                'video_id': session.get('shotlab_video_id'),
                'court_points': normalized if isinstance(normalized, list) else None,
                'court_landmarks': normalized if isinstance(normalized, dict) else None,
                'auto_landmarks': data.get('auto_landmarks'),
                'note': 'User confirmed court calibration.'
            }
            storage.save_manual_annotation(annotation)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/reset_calibration', methods=['POST'])
def reset_calibration():
    """Clear saved calibration."""
    session.pop('net_zone', None)
    session.pop('net_zone_video_id', None)
    session.pop('net_zone_signature', None)
    session.pop('rim_zone', None)
    session.pop('rim_zone_video_id', None)
    session.pop('rim_zone_signature', None)
    session.pop('court_points', None)
    session.pop('court_landmarks', None)
    session.pop('court_calibration_video_id', None)
    session.pop('court_calibration_signature', None)
    session.modified = True
    return jsonify({'success': True})

@app.route('/api/shotlab_clip')
def shotlab_clip_endpoint():
    """Serve a short clip for a detected shot."""
    try:
        session_id = request.args.get('session_id', '').strip()
        shot_index = int(request.args.get('shot_index', '-1'))
        clip_path = extract_shot_clip(session_id, shot_index)
        return send_file(clip_path, mimetype='video/mp4')
    except Exception as e:
        import traceback
        print(f"ShotLab clip error: {e}")
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/shotlab_video')
def shotlab_video_endpoint():
    """Serve the original ShotLab video (supports range requests)."""
    session_id = request.args.get('session_id', '').strip()
    session = shotlab_sessions.get(session_id)
    if session is None:
        abort(404)
    video_path = session.get('video_path')
    if not video_path or not os.path.exists(video_path):
        abort(404)

    mime = mimetypes.guess_type(video_path)[0] or 'video/mp4'
    range_header = request.headers.get('Range', None)
    if not range_header:
        return send_file(video_path, mimetype=mime, conditional=True)

    size = os.path.getsize(video_path)
    match = re.match(r'bytes=(\d+)-(\d*)', range_header)
    if not match:
        return send_file(video_path, mimetype=mime, conditional=True)

    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) else size - 1
    end = min(end, size - 1)
    if start > end:
        return send_file(video_path, mimetype=mime, conditional=True)

    length = end - start + 1
    with open(video_path, 'rb') as video_file:
        video_file.seek(start)
        data = video_file.read(length)

    response = Response(data, 206, mimetype=mime, direct_passthrough=True)
    response.headers.add('Content-Range', f'bytes {start}-{end}/{size}')
    response.headers.add('Accept-Ranges', 'bytes')
    response.headers.add('Content-Length', str(length))
    return response

@app.route('/api/process_shotlab_v4', methods=['POST'])
def process_shotlab_v4():
    """Process session video with one-time net zone calibration."""
    try:
        overall_start = time.time()
        if SHOTLAB_DEBUG_CALIBRATION:
            print("\n=== STARTING ANALYSIS ===")
            print(f"Session keys: {list(session.keys())}")
        update_shotlab_status('starting', 'Initializing ShotLab...', 0.0)
        session_id = None
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': 'No video provided'}), 400
        if not MEDIAPIPE_AVAILABLE:
            return jsonify({'success': False, 'error': 'MediaPipe not available on server'}), 500

        ok, error = initialize_shotlab_models()
        if not ok:
            update_shotlab_status('error', error, 0.0)
            return jsonify({'success': False, 'error': error}), 500

        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400

        filename = video_file.filename
        ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
        if ext not in app.config['ALLOWED_EXTENSIONS']:
            return jsonify({'success': False, 'error': 'Invalid file type'}), 400

        from werkzeug.utils import secure_filename
        safe_name = secure_filename(filename)
        timestamp = str(int(time.time()))
        save_name = f"shotlab_{timestamp}_{safe_name}"
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], save_name)
        update_shotlab_status('saving', 'Saving uploaded video...', 0.02)
        video_file.save(video_path)

        collect_training_data = request.form.get('collect_training_data', 'true').lower() == 'true'
        collection_session_id = None
        collection_metadata = {
            'video_id': save_name,
            'original_filename': filename,
            'analysis_version': 'shotlab_v4',
            'collect_training_data': collect_training_data
        }
        if collect_training_data and Config.COLLECT_TRAINING_DATA:
            collection_session_id = f"{timestamp}_{uuid.uuid4().hex[:6]}"
            session['shotlab_collection_id'] = collection_session_id
        session['shotlab_video_id'] = save_name
        session['shotlab_video_path'] = video_path
        session['shotlab_video_signature'] = build_video_signature(video_path, filename)
        session['shotlab_collect_training'] = collect_training_data
        session.modified = True

        warnings = []

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ret, first_frame = cap.read()
        cap.release()
        if not ret or first_frame is None:
            update_shotlab_status('error', 'Unable to read video', 0.0)
            return jsonify({'success': False, 'error': 'Unable to read video'}), 500

        update_shotlab_status('court', 'Preparing court calibration...', 0.06)
        transform_matrix = None
        transform_meta = None
        court_keypoints = []
        court_preview = None
        court_shape = first_frame.shape
        court_auto_debug = {
            'samples': 0,
            'total_frames': total_frames,
            'best_keypoints': 0,
            'transform_available': False,
            'manual_only': True
        }
        manual_court_shape = first_frame.shape
        court_calibration = None
        if manual_court_shape is not None:
            h_c, w_c = manual_court_shape[:2]
            court_calibration = {
                'court_frame': court_preview,
                'width': int(w_c),
                'height': int(h_c),
                'frame_idx': court_auto_debug.get('best_frame'),
                'landmark_mode': True,
                'landmarks': list(COURT_LANDMARKS.keys())
            }
            if court_calibration['court_frame'] is None and first_frame is not None:
                court_calibration['court_frame'] = encode_frame_base64(first_frame)

        court_source = 'manual'
        if transform_matrix is None:
            saved_landmarks = session.get('court_landmarks') if session else None
            saved_points = session.get('court_points') if session else None
            calibration_video_id = session.get('court_calibration_video_id') if session else None
            calibration_signature = session.get('court_calibration_signature') if session else None
            current_signature = session.get('shotlab_video_signature') if session else None
            if calibration_video_id != save_name and (calibration_signature != current_signature):
                saved_landmarks = None
                saved_points = None
            if SHOTLAB_DEBUG_CALIBRATION:
                print(f"Loaded court landmarks: {list(saved_landmarks.keys()) if isinstance(saved_landmarks, dict) else None}")
                print(f"Loaded court points: {len(saved_points) if isinstance(saved_points, list) else 0}")
                print(f"Court calibration video id: {calibration_video_id} | current video id: {save_name}")
                print(f"Court calibration signature: {calibration_signature} | current signature: {current_signature}")
            if saved_landmarks:
                manual_transform, transform_meta = manual_court_transform_from_landmarks(saved_landmarks, manual_court_shape)
                if manual_transform is not None:
                    transform_matrix = manual_transform
                    court_source = 'landmarks'
            if transform_matrix is None:
                manual_transform = manual_court_transform_from_points(saved_points, manual_court_shape)
                if manual_transform is not None:
                    transform_matrix = manual_transform
                    transform_meta = {'type': 'legacy'}
                    court_source = 'session'
            if transform_matrix is None:
                warnings.append('court_transform_unavailable')
                update_shotlab_status('complete', 'Court calibration required', 1.0)
                auto_basket = None
                rim_guess = detect_rim(first_frame)
                if rim_guess is not None:
                    h_c, w_c = first_frame.shape[:2]
                    auto_basket = {
                        'x_norm': float(rim_guess.get('x', 0) / w_c),
                        'y_norm': float(rim_guess.get('y', 0) / h_c),
                        'confidence': float(rim_guess.get('confidence', 0.0)),
                        'source': rim_guess.get('source', 'auto')
                    }
                return jsonify({
                    'success': True,
                    'needs_calibration': True,
                    'calibration_frame': court_calibration.get('court_frame') if court_calibration else encode_frame_base64(first_frame),
                    'calibration_type': 'court',
                    'auto_calibration': {
                        'landmarks': {'basket': auto_basket} if auto_basket else None,
                        'confidence': auto_basket.get('confidence') if auto_basket else None,
                        'source': auto_basket.get('source') if auto_basket else None
                    } if auto_basket else None,
                    'message': 'Select basket, free throw, both wings, and one baseline corner to continue.'
                })

        court_debug = {
            'court_keypoints': len(court_keypoints),
            'court_transform_available': transform_matrix is not None,
            'auto': court_auto_debug,
            'preview_available': court_preview is not None,
            'source': court_source,
            'transform_type': transform_meta.get('type') if transform_meta else None
        }

        update_shotlab_status('pose', 'Running pose detection...', 0.1)
        pose_start = time.time()
        pose_frames, fps = process_video_for_pose(
            video_path,
            frame_stride=SHOTLAB_POSE_STRIDE,
            progress_callback=lambda i, t, p: update_shotlab_status('pose', f'Pose frames {i}/{t}', 0.1 + p * 0.35)
        )
        if SHOTLAB_INTERPOLATE_ANGLES:
            pose_frames = interpolate_missing_angles(pose_frames)
        pose_elapsed = time.time() - pose_start
        print(f"Pose detection completed in {pose_elapsed:.1f}s")
        collection_metadata['fps'] = float(fps or 0.0)
        shot_attempts, shot_detection_debug = detect_shot_attempts_from_pose(pose_frames, fps)
        pose_shot_count = len(shot_attempts)
        pose_debug = summarize_pose_states(pose_frames)
        pose_debug.update({
            'fps': float(fps or 0.0),
            'frame_stride': SHOTLAB_FRAME_STRIDE,
            'shot_attempts_detected': len(shot_attempts),
            'shot_detection': shot_detection_debug
        })

        if not shot_attempts:
            update_shotlab_status('complete', 'No shots detected', 1.0)
            ball_debug = {
                'processed_frames': 0,
                'timeouts': 0,
                'errors': 0,
                'total_frames': 0,
                'tracks': 0,
                'windows': [],
                'window_frames': 0,
                'window_count': 0,
                'stride': SHOTLAB_BALL_STRIDE,
                'skipped': 'no_shot_attempts'
            }
            rim_debug = {
                'source': 'manual',
                'auto': {'samples': 0, 'rim_available': False, 'manual_only': True},
                'available': False
            }
            return jsonify({
                'success': True,
                'shots': [],
                'zone_stats': {},
                'total_attempts': 0,
                'total_makes': 0,
                'warnings': warnings,
                'debug': {
                    'court': court_debug,
                    'pose': pose_debug,
                    'ball': ball_debug,
                    'rim': rim_debug,
                    'net_zone': {'available': False}
                },
                'calibration': {
                    'net_zone_required': False,
                    'court': court_calibration,
                    'court_required': False
                },
                'session_id': session_id
            })

        net_zone_norm = session.get('net_zone') if session else None
        net_zone_video_id = session.get('net_zone_video_id') if session else None
        net_zone_signature = session.get('net_zone_signature') if session else None
        current_signature = session.get('shotlab_video_signature') if session else None
        if net_zone_video_id != save_name and (net_zone_signature != current_signature):
            net_zone_norm = None
        rim_zone_norm = session.get('rim_zone') if session else None
        rim_zone_video_id = session.get('rim_zone_video_id') if session else None
        rim_zone_signature = session.get('rim_zone_signature') if session else None
        if rim_zone_video_id != save_name and (rim_zone_signature != current_signature):
            rim_zone_norm = None
        if SHOTLAB_DEBUG_CALIBRATION:
            print(f"Loaded net_zone: {net_zone_norm}")
            print(f"Net zone video id: {net_zone_video_id} | current video id: {save_name}")
            print(f"Net zone signature: {net_zone_signature} | current signature: {current_signature}")
            print(f"Loaded rim_zone: {rim_zone_norm}")
        net_zone = denormalize_net_zone(net_zone_norm, first_frame.shape) if net_zone_norm else None
        rim_zone = denormalize_rim_zone(rim_zone_norm, first_frame.shape) if rim_zone_norm else None
        if rim_zone is None and net_zone is not None:
            rim_zone = rim_zone_from_net_zone(net_zone)
        net_zone_source = 'session' if net_zone is not None else None

        update_shotlab_status('rim', 'Preparing net zone calibration...', 0.48)
        rim_position = None
        rim_source = 'auto'
        rim_shape = first_frame.shape
        rim_auto_debug = {
            'samples': 0,
            'rim_available': False,
            'manual_only': False
        }
        rim_calibration = {
            'rim_frame': encode_frame_base64(first_frame),
            'width': int(first_frame.shape[1]),
            'height': int(first_frame.shape[0]),
            'frame_idx': 0
        }
        auto_net_zone = None
        auto_confidence = 0.0

        if net_zone is None:
            rim_position, rim_auto_debug, rim_calibration, rim_source = detect_rim_multi(
                video_path,
                shot_attempts,
                fps,
                num_samples=SHOTLAB_CALIBRATION_SAMPLES
            )
            if rim_position is not None:
                auto_confidence = float(rim_position.get('confidence', 0.0))
                net_zone = build_net_zone_from_rim(rim_position, rim_shape or first_frame.shape)
                if net_zone is not None:
                    net_zone_source = 'rim_auto'
                    auto_net_zone = normalize_net_zone(net_zone, rim_shape or first_frame.shape)
        if rim_position is None and rim_zone is not None:
            rim_position = rim_zone_to_position(rim_zone)
            rim_source = 'manual'

        if net_zone_source == 'rim_auto' and auto_net_zone is not None:
            calibration_frame = None
            if rim_calibration and rim_calibration.get('rim_frame'):
                calibration_frame = rim_calibration.get('rim_frame')
            else:
                calibration_frame = encode_frame_base64(first_frame)
            update_shotlab_status('complete', 'Net zone auto-detected', 1.0)
            return jsonify({
                'success': True,
                'needs_calibration': True,
                'calibration_type': 'net_zone',
                'calibration_frame': calibration_frame,
                'auto_calibration': {
                    'net_zone': auto_net_zone,
                    'confidence': auto_confidence,
                    'source': rim_source
                },
                'message': 'Auto-detected the net zone. Confirm or adjust to continue.'
            })

        if net_zone is None:
            calibration_frame = None
            if rim_calibration and rim_calibration.get('rim_frame'):
                calibration_frame = rim_calibration.get('rim_frame')
            else:
                calibration_frame = encode_frame_base64(first_frame)
            update_shotlab_status('complete', 'Net zone calibration required', 1.0)
            return jsonify({
                'success': True,
                'needs_calibration': True,
                'calibration_type': 'net_zone',
                'calibration_frame': calibration_frame,
                'message': 'Mark the basket area to continue.'
            })

        update_shotlab_status('ball', f'Tracking ball near {len(shot_attempts)} shots...', 0.5)
        collection_metadata['model'] = get_detection_model().model_label
        collection_context = None
        if collection_session_id:
            collection_context = {
                'session_id': collection_session_id,
                'video_metadata': collection_metadata
            }
        ball_start = time.time()
        ball_tracks, ball_debug = process_video_for_ball_tracking(
            video_path,
            frame_stride=SHOTLAB_BALL_STRIDE,
            shot_attempts=shot_attempts,
            fps=fps,
            progress_callback=lambda i, t, p: update_shotlab_status('ball', f'Ball window frames {i}/{t}', 0.5 + p * 0.35),
            collection_context=collection_context
        )
        ball_elapsed = time.time() - ball_start
        print(f"Ball tracking completed in {ball_elapsed:.1f}s")

        deduped_shots, dedupe_debug = dedupe_shots_by_release(shot_attempts, fps)
        if dedupe_debug:
            shot_detection_debug['dedupe'] = {
                'kept': dedupe_debug.get('kept', 0),
                'dropped': dedupe_debug.get('dropped', 0)
            }
        frame_height = int(first_frame.shape[0]) if first_frame is not None else None
        frame_width = int(first_frame.shape[1]) if first_frame is not None else None
        court_points = session.get('court_landmarks') if session else None
        if court_points is None and session:
            court_points = session.get('court_points')
        camera_info = estimate_camera_position(court_points, frame_width, frame_height)
        camera_position = camera_info.get('position', 'unknown')
        filtered_shots, filter_debug = filter_non_jump_shots(
            deduped_shots,
            pose_frames,
            ball_tracks,
            fps,
            rim_zone=rim_zone,
            net_zone=net_zone,
            frame_height=frame_height,
            camera_position=camera_position
        )
        filtered_shots = filter_false_positives(
            filtered_shots,
            ball_tracks,
            rim_zone,
            net_zone,
            pose_frames,
            frame_height,
            camera_position=camera_position,
            debug=filter_debug
        )
        shot_detection_debug['filter'] = filter_debug
        shot_detection_debug['false_positive_filter'] = filter_debug.get('false_positive_filter', {})
        shot_attempts = filtered_shots
        if SHOTLAB_DEBUG_REJECTED_SHOTS and filter_debug.get('dropped_shots'):
            save_rejected_shot_debug(video_path, filter_debug.get('dropped_shots'))
        if SHOTLAB_DEBUG_REJECTED_SHOTS and filter_debug.get('dropped_shots'):
            save_rejected_shot_debug(video_path, filter_debug.get('dropped_shots'))

        session_id = register_shotlab_session(video_path, fps, shot_attempts, rim_position, net_zone, ball_tracks) if shot_attempts else None
        if session_id and SHOTLAB_CLIP_PREGENERATE:
            pre_generate_shot_clips_async(session_id)

        update_shotlab_status('analyze', 'Analyzing shots...', 0.86)
        release_frames = fetch_frames_by_index(
            video_path,
            [shot['release_frame'] for shot in shot_attempts if shot.get('release_frame') is not None]
        )

        shots_analysis = []
        zone_stats = defaultdict(lambda: {
            'attempts': 0,
            'makes': 0,
            'score_total': 0.0,
            'score_count': 0,
            'benchmark_mean': SHOTLAB_DEFAULT_BENCHMARK,
            'benchmark_std': SHOTLAB_DEFAULT_STD
        })
        release_search_gap_frames = max(1, int(SHOTLAB_RELEASE_SEARCH_WINDOW_SECONDS * fps))
        outcome_reasons = defaultdict(int)
        unknown_zones = 0
        shots_with_scores = 0
        clip_before_frames = max(0, int(SHOTLAB_CLIP_BEFORE_SECONDS * fps))
        clip_after_frames = max(0, int(SHOTLAB_CLIP_AFTER_SECONDS * fps))
        total_frames = shotlab_sessions.get(session_id, {}).get('total_frames', 0) if session_id else 0
        video_url = f'/api/shotlab_video?session_id={session_id}' if session_id else None

        ball_ordered, ball_frames = build_ball_track_index(ball_tracks)
        ball_quality_counts = {'high': 0, 'mid': 0, 'low': 0}
        classification_methods = defaultdict(int)
        rim_zone_box = rim_zone or rim_position_to_zone(rim_position)
        frame_height = int(first_frame.shape[0]) if first_frame is not None else None
        frame_width = int(first_frame.shape[1]) if first_frame is not None else None
        court_points = session.get('court_landmarks') if session else None
        if court_points is None and session:
            court_points = session.get('court_points')
        classifier = (
            IntelligentOutcomeClassifier(
                rim_zone=rim_zone_box,
                net_zone=net_zone,
                court_points=court_points,
                frame_width=frame_width,
                frame_height=frame_height
            )
            if SHOTLAB_USE_INTELLIGENT_OUTCOME else None
        )

        print("=== ZONE COORDINATES ===")
        print(f"Rim zone: {rim_zone_box}")
        print(f"Net zone: {net_zone}")
        if rim_zone_box:
            if 'x' in rim_zone_box and 'width' in rim_zone_box:
                rim_center_x = rim_zone_box['x'] + rim_zone_box['width'] / 2.0
                rim_center_y = rim_zone_box['y'] + rim_zone_box['height'] / 2.0
                rim_width = rim_zone_box['width']
                rim_height = rim_zone_box['height']
            else:
                rim_center_x = (rim_zone_box['x1'] + rim_zone_box['x2']) / 2.0
                rim_center_y = (rim_zone_box['y1'] + rim_zone_box['y2']) / 2.0
                rim_width = rim_zone_box['x2'] - rim_zone_box['x1']
                rim_height = rim_zone_box['y2'] - rim_zone_box['y1']
            print(
                f"Rim center: ({rim_center_x:.0f}, {rim_center_y:.0f}), "
                f"size: {rim_width:.0f}x{rim_height:.0f}"
            )

        for idx, shot in enumerate(shot_attempts):
            release_frame = shot.get('release_frame', shot['start_frame'])
            pose_entry = get_pose_entry_with_angles(pose_frames, release_frame, release_search_gap_frames)
            if pose_entry is None:
                pose_entry = get_nearest_pose_entry(pose_frames, release_frame)
            foot_pos = pose_entry.get('foot_pos') if pose_entry else None
            court_pos = player_to_court_position(
                foot_pos,
                transform_matrix,
                transform_meta=transform_meta
            ) if foot_pos and transform_matrix is not None else None

            zone = 'unknown'
            if court_pos is not None:
                zone = classify_shot_zone(float(court_pos[0]), float(court_pos[1]))
            else:
                unknown_zones += 1

            shot_rim = rim_position
            if shot_rim is None and release_frame in release_frames:
                shot_rim = detect_rim(release_frames[release_frame])

            outcome_window_extra = int(SHOTLAB_OUTCOME_WINDOW_AFTER_SECONDS * fps) if fps else 0
            outcome_end_frame = release_frame + max(0, outcome_window_extra)
            shot_tracks = get_tracks_in_window(ball_ordered, ball_frames, shot['start_frame'], outcome_end_frame)
            ball_quality = compute_ball_quality(shot_tracks, shot['start_frame'], outcome_end_frame, fps, stride=SHOTLAB_BALL_STRIDE)
            if ball_quality >= 0.6:
                ball_quality_counts['high'] += 1
            elif ball_quality >= 0.3:
                ball_quality_counts['mid'] += 1
            else:
                ball_quality_counts['low'] += 1

            if classifier is not None:
                shot_tracks_for_classifier = [
                    {
                        'frame': t.get('frame'),
                        'center': (t.get('x'), t.get('y')),
                        'confidence': t.get('confidence'),
                        'width': t.get('width'),
                        'height': t.get('height')
                    }
                    for t in shot_tracks
                ]
                result = classifier.classify_shot(shot_tracks_for_classifier)
                print(f"=== CLASSIFICATION: Shot {release_frame} ===")
                print(f"  Outcome: {result.outcome}, confidence={result.confidence:.2f}")
                print(f"  Camera position: {getattr(result, 'camera_position', 'unknown')}")
                if getattr(result, 'method_details', None):
                    for method in result.method_details:
                        print(
                            f"  Method '{method.get('method')}': outcome={method.get('outcome')}, "
                            f"confidence={method.get('confidence', 0):.2f}, "
                            f"weight={method.get('weight', 0):.2f}, "
                            f"reason={method.get('reason', 'N/A')}"
                        )
                outcome = result.outcome
                outcome_debug = {
                    'reason': result.method,
                    'confidence': result.confidence,
                    'camera_position': result.camera_position,
                    'method_details': result.method_details,
                    'details': result.details
                }
                classification_methods[result.method] += 1
            else:
                outcome, outcome_debug = classify_shot_outcome_tiered(
                    shot_tracks,
                    shot_rim,
                    net_zone,
                    shot['start_frame'],
                    outcome_end_frame,
                    ball_quality
                )
            outcome_debug['ball_quality'] = float(ball_quality)
            outcome_debug['trajectory_points'] = outcome_debug.get('trajectory_points', len(shot_tracks))
            outcome_reasons[outcome_debug.get('reason', 'unknown')] += 1

            form_score = get_form_score_for_shot(
                pose_frames,
                release_frame,
                shot['start_frame'],
                outcome_end_frame,
                release_search_gap_frames
            )

            if form_score is not None:
                tracks_for_logging = shot_tracks_for_classifier if classifier is not None else shot_tracks
                _log_ball_trajectory(release_frame, tracks_for_logging)

            benchmark_mean, benchmark_std = get_zone_benchmark(zone)
            zone_stats[zone]['benchmark_mean'] = benchmark_mean
            zone_stats[zone]['benchmark_std'] = benchmark_std
            shotsync_score = compute_shotsync_score(form_score, benchmark_mean, benchmark_std) if form_score is not None else None

            print(
                f"Shot {release_frame}: zone={zone}, form_score={form_score}, "
                f"benchmark_mean={benchmark_mean}, benchmark_std={benchmark_std}, "
                f"shotsync_score={shotsync_score}"
            )

            zone_stats[zone]['attempts'] += 1
            if outcome == 'make':
                zone_stats[zone]['makes'] += 1
            if shotsync_score is not None:
                zone_stats[zone]['score_total'] += shotsync_score
                zone_stats[zone]['score_count'] += 1
                shots_with_scores += 1

            clip_release_frame = int(shot.get('release_frame', shot.get('start_frame', 0)))
            clip_start_frame = max(0, clip_release_frame - clip_before_frames)
            clip_end_frame = clip_release_frame + clip_after_frames
            if total_frames > 0:
                clip_end_frame = min(clip_end_frame, total_frames - 1)
            clip_start = (clip_start_frame / fps) if fps else None
            clip_end = (clip_end_frame / fps) if fps else None

            shots_analysis.append({
                'shot_number': idx + 1,
                'timestamp': shot['timestamp'],
                'zone': zone,
                'court_position': {'x': float(court_pos[0]), 'y': float(court_pos[1])} if court_pos is not None else None,
                'outcome': outcome,
                'form_score': form_score,
                'shotsync_score': shotsync_score,
                'outcome_confidence': outcome_debug.get('confidence'),
                'ball_quality': ball_quality,
                'clip_url': f'/api/shotlab_clip?session_id={session_id}&shot_index={idx}' if session_id else None,
                'clip_start': clip_start,
                'clip_end': clip_end,
                'video_url': video_url,
                'debug': {
                    'outcome_reason': outcome_debug.get('reason'),
                    'trajectory_points': outcome_debug.get('trajectory_points', 0),
                    'release_frame': release_frame,
                    'start_frame': shot['start_frame'],
                    'end_frame': shot['end_frame'],
                    'ball_quality': ball_quality,
                    'outcome_tier': outcome_debug.get('tier')
                }
            })

        zone_percentages = {}
        for zone, stats in zone_stats.items():
            attempts = stats['attempts']
            makes = stats['makes']
            zone_percentages[zone] = {
                'attempts': attempts,
                'makes': makes,
                'percentage': (makes / attempts * 100.0) if attempts > 0 else 0.0,
                'shotsync_score': (stats['score_total'] / stats['score_count']) if stats['score_count'] > 0 else None,
                'benchmark': stats.get('benchmark_mean', SHOTLAB_DEFAULT_BENCHMARK),
                'benchmark_std': stats.get('benchmark_std', SHOTLAB_DEFAULT_STD)
            }

        total_makes = sum(1 for s in shots_analysis if s['outcome'] == 'make')
        processing_seconds = time.time() - overall_start
        log_shotlab_summary(
            processing_seconds,
            shots_analysis,
            pose_shot_count,
            dedupe_debug,
            filter_debug,
            ball_debug,
            rim_position,
            rim_zone,
            net_zone,
            transform_matrix,
            warnings=warnings
        )
        debug_summary = {
            'court': court_debug,
            'pose': pose_debug,
            'ball': ball_debug,
            'rim': {
                'source': rim_source,
                'auto': rim_auto_debug,
                'available': rim_position is not None
            },
            'net_zone': {
                'source': net_zone_source,
                'available': net_zone is not None
            },
            'shots': {
                'shot_attempts': len(shot_attempts),
                'shots_with_scores': shots_with_scores,
                'unknown_zones': unknown_zones,
                'outcome_reasons': dict(outcome_reasons),
                'ball_quality': ball_quality_counts,
                'classification_methods': dict(classification_methods)
            }
        }

        update_shotlab_status('complete', 'Analysis complete', 1.0)
        return jsonify({
            'success': True,
            'shots': shots_analysis,
            'zone_stats': zone_percentages,
            'total_attempts': len(shots_analysis),
            'total_makes': total_makes,
            'warnings': warnings,
            'debug': debug_summary,
            'calibration': {
                'net_zone_required': False,
                'court': court_calibration,
                'court_required': False
            },
            'video_url': video_url,
            'session_id': session_id
        })

    except Exception as e:
        update_shotlab_status('error', str(e), 0.0)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/process_shotlab_session', methods=['POST'])
def process_shotlab_session():
    """Process full shooting session video for ShotLab analysis."""
    try:
        overall_start = time.time()
        update_shotlab_status('starting', 'Initializing ShotLab...', 0.0)
        session_id = None
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': 'No video provided'}), 400
        if not MEDIAPIPE_AVAILABLE:
            return jsonify({'success': False, 'error': 'MediaPipe not available on server'}), 500

        ok, error = initialize_shotlab_models()
        if not ok:
            update_shotlab_status('error', error, 0.0)
            return jsonify({'success': False, 'error': error}), 500

        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400

        filename = video_file.filename
        ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
        if ext not in app.config['ALLOWED_EXTENSIONS']:
            return jsonify({'success': False, 'error': 'Invalid file type'}), 400

        from werkzeug.utils import secure_filename
        safe_name = secure_filename(filename)
        timestamp = str(int(time.time()))
        save_name = f"shotlab_{timestamp}_{safe_name}"
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], save_name)
        update_shotlab_status('saving', 'Saving uploaded video...', 0.02)
        video_file.save(video_path)

        collect_training_data = request.form.get('collect_training_data', 'true').lower() == 'true'
        collection_session_id = None
        collection_metadata = {
            'video_id': save_name,
            'original_filename': filename,
            'analysis_version': 'shotlab_session',
            'collect_training_data': collect_training_data
        }
        if collect_training_data and Config.COLLECT_TRAINING_DATA:
            collection_session_id = f"{timestamp}_{uuid.uuid4().hex[:6]}"
            session['shotlab_collection_id'] = collection_session_id
        session['shotlab_video_id'] = save_name
        session['shotlab_video_path'] = video_path
        session['shotlab_video_signature'] = build_video_signature(video_path, filename)
        session['shotlab_collect_training'] = collect_training_data
        session.modified = True

        warnings = []

        # Read a reference frame for sizing/manual calibration.
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ret, first_frame = cap.read()
        cap.release()
        if not ret or first_frame is None:
            update_shotlab_status('error', 'Unable to read video', 0.0)
            return jsonify({'success': False, 'error': 'Unable to read video'}), 500

        manual_rim = None
        net_zone = None

        # Manual court calibration only.
        update_shotlab_status('court', 'Preparing court calibration...', 0.06)
        transform_matrix = None
        transform_meta = None
        court_keypoints = []
        court_preview = None
        court_shape = first_frame.shape
        court_auto_debug = {
            'samples': 0,
            'total_frames': total_frames,
            'best_keypoints': 0,
            'transform_available': False,
            'manual_only': True
        }
        manual_court_shape = first_frame.shape
        court_source = 'manual'
        saved_landmarks = session.get('court_landmarks') if session else None
        saved_points = session.get('court_points') if session else None
        calibration_video_id = session.get('court_calibration_video_id') if session else None
        calibration_signature = session.get('court_calibration_signature') if session else None
        current_signature = session.get('shotlab_video_signature') if session else None
        if calibration_video_id != save_name and (calibration_signature != current_signature):
            saved_landmarks = None
            saved_points = None
        if saved_landmarks:
            manual_court_transform, transform_meta = manual_court_transform_from_landmarks(saved_landmarks, manual_court_shape)
            if manual_court_transform is not None:
                transform_matrix = manual_court_transform
                court_source = 'landmarks'
        if transform_matrix is None and saved_points:
            manual_court_transform = manual_court_transform_from_points(saved_points, manual_court_shape)
            if manual_court_transform is not None:
                transform_matrix = manual_court_transform
                transform_meta = {'type': 'legacy'}
                court_source = 'session'
        if transform_matrix is None:
            manual_court_transform = manual_court_transform_from_request(request.form or {}, manual_court_shape)
            if manual_court_transform is not None:
                transform_matrix = manual_court_transform
                transform_meta = {'type': 'legacy'}
                court_source = 'manual'
                court_auto_debug['manual_override'] = True
        if transform_matrix is None:
            warnings.append('court_transform_unavailable')

        court_calibration = None
        if manual_court_shape is not None:
            h_c, w_c = manual_court_shape[:2]
            court_calibration = {
                'court_frame': court_preview,
                'width': int(w_c),
                'height': int(h_c),
                'frame_idx': court_auto_debug.get('best_frame'),
                'landmark_mode': True,
                'landmarks': list(COURT_LANDMARKS.keys())
            }
            if court_calibration['court_frame'] is None and first_frame is not None:
                court_calibration['court_frame'] = encode_frame_base64(first_frame)

        court_debug = {
            'court_keypoints': len(court_keypoints),
            'court_transform_available': transform_matrix is not None,
            'auto': court_auto_debug,
            'preview_available': court_preview is not None,
            'source': court_source,
            'transform_type': transform_meta.get('type') if transform_meta else None
        }

        # If we still can't map the court, stop here to save model credits.
        if transform_matrix is None:
            update_shotlab_status('complete', 'Court calibration required', 1.0)
            auto_basket = None
            rim_guess = detect_rim(first_frame)
            if rim_guess is not None:
                h_c, w_c = first_frame.shape[:2]
                auto_basket = {
                    'x_norm': float(rim_guess.get('x', 0) / w_c),
                    'y_norm': float(rim_guess.get('y', 0) / h_c),
                    'confidence': float(rim_guess.get('confidence', 0.0)),
                    'source': rim_guess.get('source', 'auto')
                }
            return jsonify({
                'success': True,
                'shots': [],
                'zone_stats': {},
                'total_attempts': 0,
                'total_makes': 0,
                'warnings': warnings,
                'debug': {
                    'court': court_debug,
                    'pose': {},
                    'ball': {},
                    'rim': {}
                },
                'calibration': {
                    'rim': None,
                    'rim_required': False,
                    'net_zone': None,
                    'net_zone_required': False,
                    'court': court_calibration,
                    'court_required': True
                },
                'auto_calibration': {
                    'landmarks': {'basket': auto_basket} if auto_basket else None,
                    'confidence': auto_basket.get('confidence') if auto_basket else None,
                    'source': auto_basket.get('source') if auto_basket else None
                } if auto_basket else None,
                'analysis_skipped': 'court_missing'
            })

        # Process pose and ball tracking
        update_shotlab_status('pose', 'Running pose detection...', 0.1)
        pose_start = time.time()
        pose_frames, fps = process_video_for_pose(
            video_path,
            frame_stride=SHOTLAB_POSE_STRIDE,
            progress_callback=lambda i, t, p: update_shotlab_status('pose', f'Pose frames {i}/{t}', 0.1 + p * 0.35)
        )
        if SHOTLAB_INTERPOLATE_ANGLES:
            pose_frames = interpolate_missing_angles(pose_frames)
        pose_elapsed = time.time() - pose_start
        print(f"Pose detection completed in {pose_elapsed:.1f}s")
        shot_attempts, shot_detection_debug = detect_shot_attempts_from_pose(pose_frames, fps)
        pose_shot_count = len(shot_attempts)
        pose_debug = summarize_pose_states(pose_frames)
        pose_debug.update({
            'fps': float(fps or 0.0),
            'frame_stride': SHOTLAB_FRAME_STRIDE,
            'shot_attempts_detected': len(shot_attempts),
            'shot_detection': shot_detection_debug
        })

        if not shot_attempts:
            update_shotlab_status('complete', 'No shots detected', 1.0)
            manual_rim_no_shots = manual_rim_from_request(request.form or {}, first_frame.shape)
            ball_debug = {
                'processed_frames': 0,
                'timeouts': 0,
                'errors': 0,
                'total_frames': 0,
                'tracks': 0,
                'windows': [],
                'window_frames': 0,
                'window_count': 0,
                'stride': SHOTLAB_BALL_STRIDE,
                'skipped': 'no_shot_attempts'
            }
            rim_debug = {
                'source': 'manual' if manual_rim_no_shots is not None else 'auto',
                'auto': {'samples': 0, 'rim_available': False},
                'available': manual_rim_no_shots is not None
            }
            return jsonify({
                'success': True,
                'shots': [],
                'zone_stats': {},
                'total_attempts': 0,
                'total_makes': 0,
                'warnings': warnings,
                'debug': {
                    'court': court_debug,
                    'pose': pose_debug,
                    'ball': ball_debug,
                    'rim': rim_debug
                },
                'calibration': {
                    'rim': None,
                    'rim_required': False,
                    'net_zone': None,
                    'net_zone_required': False,
                    'court': court_calibration,
                    'court_required': transform_matrix is None
                },
                'session_id': session_id
            })

        update_shotlab_status('rim', 'Preparing rim/net zone calibration...', 0.48)
        rim_position = None
        rim_source = 'auto'
        rim_shape = first_frame.shape
        rim_auto_debug = {
            'samples': 0,
            'rim_available': False,
            'manual_only': False
        }
        rim_calibration = {
            'rim_frame': encode_frame_base64(first_frame),
            'width': int(first_frame.shape[1]),
            'height': int(first_frame.shape[0]),
            'frame_idx': 0
        }
        manual_rim = manual_rim_from_request(request.form or {}, rim_shape or first_frame.shape)
        if manual_rim is not None:
            rim_position = manual_rim
            rim_source = 'manual'
            rim_auto_debug['manual_override'] = True

        net_zone = manual_net_zone_from_request(request.form or {}, rim_shape or first_frame.shape)
        net_zone_source = 'manual' if net_zone is not None else None
        auto_net_zone = None
        auto_confidence = 0.0

        rim_zone_norm = session.get('rim_zone') if session else None
        rim_zone_video_id = session.get('rim_zone_video_id') if session else None
        rim_zone_signature = session.get('rim_zone_signature') if session else None
        current_signature = session.get('shotlab_video_signature') if session else None
        if rim_zone_video_id != save_name and (rim_zone_signature != current_signature):
            rim_zone_norm = None
        rim_zone = denormalize_rim_zone(rim_zone_norm, first_frame.shape) if rim_zone_norm else None
        if rim_zone is None and net_zone is not None:
            rim_zone = rim_zone_from_net_zone(net_zone)

        if net_zone is None and rim_position is None:
            rim_position, rim_auto_debug, rim_calibration, rim_source = detect_rim_multi(
                video_path,
                shot_attempts,
                fps,
                num_samples=SHOTLAB_CALIBRATION_SAMPLES
            )
            if rim_position is not None:
                auto_confidence = float(rim_position.get('confidence', 0.0))
                net_zone = build_net_zone_from_rim(rim_position, rim_shape or first_frame.shape)
                if net_zone is not None:
                    net_zone_source = 'rim_auto'
                    auto_net_zone = normalize_net_zone(net_zone, rim_shape or first_frame.shape)
        if rim_position is None and rim_zone is not None:
            rim_position = rim_zone_to_position(rim_zone)
            rim_source = 'manual'

        if rim_position is None:
            warnings.append('rim_detection_unavailable_auto')
            if rim_calibration is None:
                rim_calibration = {
                    'rim_frame': encode_frame_base64(first_frame),
                    'width': int(first_frame.shape[1]),
                    'height': int(first_frame.shape[0]),
                    'frame_idx': 0
                }
            elif not rim_calibration.get('rim_frame'):
                rim_calibration['rim_frame'] = encode_frame_base64(first_frame)
            rim_auto_debug['rim_available'] = False

        net_zone_calibration = None
        if rim_calibration is not None:
            net_zone_calibration = dict(rim_calibration)
            if not net_zone_calibration.get('net_zone_frame'):
                net_zone_calibration['net_zone_frame'] = net_zone_calibration.get('rim_frame')

        if rim_position is None and net_zone is None:
            update_shotlab_status('complete', 'Net zone calibration required', 1.0)
            return jsonify({
                'success': True,
                'shots': [],
                'zone_stats': {},
                'total_attempts': 0,
                'total_makes': 0,
                'warnings': warnings,
                'debug': {
                    'court': court_debug,
                    'pose': pose_debug,
                    'ball': {},
                    'rim': rim_auto_debug,
                    'net_zone': {
                        'source': net_zone_source,
                        'available': False
                    }
                },
                'calibration': {
                    'rim': rim_calibration,
                    'rim_required': False,
                    'net_zone': net_zone_calibration,
                    'net_zone_required': True,
                    'court': court_calibration,
                    'court_required': False
                },
                'auto_calibration': {
                    'net_zone': auto_net_zone,
                    'confidence': auto_confidence,
                    'source': rim_source
                } if auto_net_zone is not None else None,
                'analysis_skipped': 'net_zone_missing'
            })

        update_shotlab_status('ball', f'Tracking ball near {len(shot_attempts)} shots...', 0.5)
        collection_metadata['model'] = get_detection_model().model_label
        collection_context = None
        if collection_session_id:
            collection_context = {
                'session_id': collection_session_id,
                'video_metadata': collection_metadata
            }
        ball_start = time.time()
        ball_tracks, ball_debug = process_video_for_ball_tracking(
            video_path,
            frame_stride=SHOTLAB_BALL_STRIDE,
            shot_attempts=shot_attempts,
            fps=fps,
            progress_callback=lambda i, t, p: update_shotlab_status('ball', f'Ball window frames {i}/{t}', 0.5 + p * 0.35),
            collection_context=collection_context
        )
        ball_elapsed = time.time() - ball_start
        print(f"Ball tracking completed in {ball_elapsed:.1f}s")

        deduped_shots, dedupe_debug = dedupe_shots_by_release(shot_attempts, fps)
        if dedupe_debug:
            shot_detection_debug['dedupe'] = {
                'kept': dedupe_debug.get('kept', 0),
                'dropped': dedupe_debug.get('dropped', 0)
            }
        frame_height = int(first_frame.shape[0]) if first_frame is not None else None
        frame_width = int(first_frame.shape[1]) if first_frame is not None else None
        court_points = session.get('court_landmarks') if session else None
        if court_points is None and session:
            court_points = session.get('court_points')
        camera_info = estimate_camera_position(court_points, frame_width, frame_height)
        camera_position = camera_info.get('position', 'unknown')
        filtered_shots, filter_debug = filter_non_jump_shots(
            deduped_shots,
            pose_frames,
            ball_tracks,
            fps,
            rim_zone=rim_zone,
            net_zone=net_zone,
            frame_height=frame_height,
            camera_position=camera_position
        )
        filtered_shots = filter_false_positives(
            filtered_shots,
            ball_tracks,
            rim_zone,
            net_zone,
            pose_frames,
            frame_height,
            camera_position=camera_position,
            debug=filter_debug
        )
        shot_detection_debug['filter'] = filter_debug
        shot_detection_debug['false_positive_filter'] = filter_debug.get('false_positive_filter', {})
        shot_attempts = filtered_shots

        session_id = register_shotlab_session(video_path, fps, shot_attempts, rim_position, net_zone, ball_tracks) if shot_attempts else None
        if session_id and SHOTLAB_CLIP_PREGENERATE:
            pre_generate_shot_clips_async(session_id)

        # Fetch release frames for rim detection fallback
        update_shotlab_status('analyze', 'Analyzing shots...', 0.86)
        release_frames = fetch_frames_by_index(
            video_path,
            [shot['release_frame'] for shot in shot_attempts if shot.get('release_frame') is not None]
        )

        shots_analysis = []
        zone_stats = defaultdict(lambda: {
            'attempts': 0,
            'makes': 0,
            'score_total': 0.0,
            'score_count': 0,
            'benchmark_mean': SHOTLAB_DEFAULT_BENCHMARK,
            'benchmark_std': SHOTLAB_DEFAULT_STD
        })
        release_search_gap_frames = max(1, int(SHOTLAB_RELEASE_SEARCH_WINDOW_SECONDS * fps))
        outcome_reasons = defaultdict(int)
        unknown_zones = 0
        shots_with_scores = 0
        clip_before_frames = max(0, int(SHOTLAB_CLIP_BEFORE_SECONDS * fps))
        clip_after_frames = max(0, int(SHOTLAB_CLIP_AFTER_SECONDS * fps))
        total_frames = shotlab_sessions.get(session_id, {}).get('total_frames', 0) if session_id else 0
        video_url = f'/api/shotlab_video?session_id={session_id}' if session_id else None

        ball_ordered, ball_frames = build_ball_track_index(ball_tracks)
        ball_quality_counts = {'high': 0, 'mid': 0, 'low': 0}
        classification_methods = defaultdict(int)
        rim_zone_box = rim_zone or rim_position_to_zone(rim_position)
        frame_height = int(first_frame.shape[0]) if first_frame is not None else None
        frame_width = int(first_frame.shape[1]) if first_frame is not None else None
        court_points = session.get('court_landmarks') if session else None
        if court_points is None and session:
            court_points = session.get('court_points')
        classifier = (
            IntelligentOutcomeClassifier(
                rim_zone=rim_zone_box,
                net_zone=net_zone,
                court_points=court_points,
                frame_width=frame_width,
                frame_height=frame_height
            )
            if SHOTLAB_USE_INTELLIGENT_OUTCOME else None
        )

        print("=== ZONE COORDINATES ===")
        print(f"Rim zone: {rim_zone_box}")
        print(f"Net zone: {net_zone}")
        if rim_zone_box:
            if 'x' in rim_zone_box and 'width' in rim_zone_box:
                rim_center_x = rim_zone_box['x'] + rim_zone_box['width'] / 2.0
                rim_center_y = rim_zone_box['y'] + rim_zone_box['height'] / 2.0
                rim_width = rim_zone_box['width']
                rim_height = rim_zone_box['height']
            else:
                rim_center_x = (rim_zone_box['x1'] + rim_zone_box['x2']) / 2.0
                rim_center_y = (rim_zone_box['y1'] + rim_zone_box['y2']) / 2.0
                rim_width = rim_zone_box['x2'] - rim_zone_box['x1']
                rim_height = rim_zone_box['y2'] - rim_zone_box['y1']
            print(
                f"Rim center: ({rim_center_x:.0f}, {rim_center_y:.0f}), "
                f"size: {rim_width:.0f}x{rim_height:.0f}"
            )

        for idx, shot in enumerate(shot_attempts):
            release_frame = shot.get('release_frame', shot['start_frame'])
            pose_entry = get_pose_entry_with_angles(pose_frames, release_frame, release_search_gap_frames)
            if pose_entry is None:
                pose_entry = get_nearest_pose_entry(pose_frames, release_frame)
            foot_pos = pose_entry.get('foot_pos') if pose_entry else None
            court_pos = player_to_court_position(
                foot_pos,
                transform_matrix,
                transform_meta=transform_meta
            ) if foot_pos else None

            zone = 'unknown'
            if court_pos is not None:
                zone = classify_shot_zone(float(court_pos[0]), float(court_pos[1]))
            else:
                unknown_zones += 1

            shot_rim = rim_position
            if shot_rim is None and release_frame in release_frames:
                shot_rim = detect_rim(release_frames[release_frame])

            outcome_window_extra = int(SHOTLAB_OUTCOME_WINDOW_AFTER_SECONDS * fps) if fps else 0
            outcome_end_frame = release_frame + max(0, outcome_window_extra)
            shot_tracks = get_tracks_in_window(ball_ordered, ball_frames, shot['start_frame'], outcome_end_frame)
            ball_quality = compute_ball_quality(shot_tracks, shot['start_frame'], outcome_end_frame, fps, stride=SHOTLAB_BALL_STRIDE)
            if ball_quality >= 0.6:
                ball_quality_counts['high'] += 1
            elif ball_quality >= 0.3:
                ball_quality_counts['mid'] += 1
            else:
                ball_quality_counts['low'] += 1

            if classifier is not None:
                shot_tracks_for_classifier = [
                    {
                        'frame': t.get('frame'),
                        'center': (t.get('x'), t.get('y')),
                        'confidence': t.get('confidence'),
                        'width': t.get('width'),
                        'height': t.get('height')
                    }
                    for t in shot_tracks
                ]
                result = classifier.classify_shot(shot_tracks_for_classifier)
                print(f"=== CLASSIFICATION: Shot {release_frame} ===")
                print(f"  Outcome: {result.outcome}, confidence={result.confidence:.2f}")
                print(f"  Camera position: {getattr(result, 'camera_position', 'unknown')}")
                if getattr(result, 'method_details', None):
                    for method in result.method_details:
                        print(
                            f"  Method '{method.get('method')}': outcome={method.get('outcome')}, "
                            f"confidence={method.get('confidence', 0):.2f}, "
                            f"weight={method.get('weight', 0):.2f}, "
                            f"reason={method.get('reason', 'N/A')}"
                        )
                outcome = result.outcome
                outcome_debug = {
                    'reason': result.method,
                    'confidence': result.confidence,
                    'camera_position': result.camera_position,
                    'method_details': result.method_details,
                    'details': result.details
                }
                classification_methods[result.method] += 1
            else:
                outcome, outcome_debug = classify_shot_outcome_tiered(
                    shot_tracks,
                    shot_rim,
                    net_zone,
                    shot['start_frame'],
                    outcome_end_frame,
                    ball_quality
                )

            outcome_debug['ball_quality'] = float(ball_quality)
            outcome_debug['trajectory_points'] = outcome_debug.get('trajectory_points', len(shot_tracks))
            outcome_reasons[outcome_debug.get('reason', 'unknown')] += 1

            form_score = get_form_score_for_shot(
                pose_frames,
                release_frame,
                shot['start_frame'],
                outcome_end_frame,
                release_search_gap_frames
            )

            if form_score is not None:
                tracks_for_logging = shot_tracks_for_classifier if classifier is not None else shot_tracks
                _log_ball_trajectory(release_frame, tracks_for_logging)

            benchmark_mean, benchmark_std = get_zone_benchmark(zone)
            zone_stats[zone]['benchmark_mean'] = benchmark_mean
            zone_stats[zone]['benchmark_std'] = benchmark_std
            shotsync_score = compute_shotsync_score(form_score, benchmark_mean, benchmark_std) if form_score is not None else None

            print(
                f"Shot {release_frame}: zone={zone}, form_score={form_score}, "
                f"benchmark_mean={benchmark_mean}, benchmark_std={benchmark_std}, "
                f"shotsync_score={shotsync_score}"
            )

            zone_stats[zone]['attempts'] += 1
            if outcome == 'make':
                zone_stats[zone]['makes'] += 1
            if shotsync_score is not None:
                zone_stats[zone]['score_total'] += shotsync_score
                zone_stats[zone]['score_count'] += 1
                shots_with_scores += 1

            clip_release_frame = int(shot.get('release_frame', shot.get('start_frame', 0)))
            clip_start_frame = max(0, clip_release_frame - clip_before_frames)
            clip_end_frame = clip_release_frame + clip_after_frames
            if total_frames > 0:
                clip_end_frame = min(clip_end_frame, total_frames - 1)
            clip_start = (clip_start_frame / fps) if fps else None
            clip_end = (clip_end_frame / fps) if fps else None

            shots_analysis.append({
                'shot_number': idx + 1,
                'timestamp': shot['timestamp'],
                'zone': zone,
                'court_position': {'x': float(court_pos[0]), 'y': float(court_pos[1])} if court_pos is not None else None,
                'outcome': outcome,
                'form_score': form_score,
                'shotsync_score': shotsync_score,
                'outcome_confidence': outcome_debug.get('confidence'),
                'ball_quality': ball_quality,
                'clip_url': f'/api/shotlab_clip?session_id={session_id}&shot_index={idx}' if session_id else None,
                'clip_start': clip_start,
                'clip_end': clip_end,
                'video_url': video_url,
                'debug': {
                    'outcome_reason': outcome_debug.get('reason'),
                    'trajectory_points': outcome_debug.get('trajectory_points', 0),
                    'release_frame': release_frame,
                    'start_frame': shot['start_frame'],
                    'end_frame': shot['end_frame'],
                    'ball_quality': ball_quality,
                    'outcome_tier': outcome_debug.get('tier')
                }
            })

        zone_percentages = {}
        for zone, stats in zone_stats.items():
            attempts = stats['attempts']
            makes = stats['makes']
            zone_percentages[zone] = {
                'attempts': attempts,
                'makes': makes,
                'percentage': (makes / attempts * 100.0) if attempts > 0 else 0.0,
                'shotsync_score': (stats['score_total'] / stats['score_count']) if stats['score_count'] > 0 else None,
                'benchmark': stats.get('benchmark_mean', SHOTLAB_DEFAULT_BENCHMARK),
                'benchmark_std': stats.get('benchmark_std', SHOTLAB_DEFAULT_STD)
            }

        total_makes = sum(1 for s in shots_analysis if s['outcome'] == 'make')
        processing_seconds = time.time() - overall_start
        log_shotlab_summary(
            processing_seconds,
            shots_analysis,
            pose_shot_count,
            dedupe_debug,
            filter_debug,
            ball_debug,
            rim_position,
            rim_zone,
            net_zone,
            transform_matrix,
            warnings=warnings
        )
        debug_summary = {
            'court': court_debug,
            'pose': pose_debug,
            'ball': ball_debug,
            'rim': {
                'source': rim_source,
                'auto': rim_auto_debug,
                'available': rim_position is not None
            },
            'net_zone': {
                'source': net_zone_source,
                'available': net_zone is not None
            },
            'shots': {
                'shot_attempts': len(shot_attempts),
                'shots_with_scores': shots_with_scores,
                'unknown_zones': unknown_zones,
                'outcome_reasons': dict(outcome_reasons),
                'ball_quality': ball_quality_counts,
                'classification_methods': dict(classification_methods)
            }
        }

        update_shotlab_status('complete', 'Analysis complete', 1.0)
        return jsonify({
            'success': True,
            'shots': shots_analysis,
            'zone_stats': zone_percentages,
            'total_attempts': len(shots_analysis),
            'total_makes': total_makes,
            'warnings': warnings,
            'debug': debug_summary,
            'calibration': {
                'rim': rim_calibration,
                'rim_required': rim_position is None and net_zone is None,
                'net_zone': net_zone_calibration,
                'net_zone_required': net_zone is None and rim_position is None,
                'court': court_calibration,
                'court_required': transform_matrix is None
            },
            'video_url': video_url,
            'session_id': session_id
        })

    except Exception as e:
        update_shotlab_status('error', str(e), 0.0)
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/send_email', methods=['POST'])
def send_email():
    """Send analysis results via email."""
    try:
        data = request.json
        firstName = data.get('firstName', '').strip()
        lastName = data.get('lastName', '').strip()
        email = data.get('email', '').strip()
        chartImage = data.get('chartImage', '')
        overallScore = data.get('overallScore', '--')
        feedback = data.get('feedback', '')
        
        # Validate inputs
        if not firstName or not lastName or not email:
            return jsonify({'success': False, 'error': 'Missing required fields'}), 400
        
        # Use Brevo if configured, otherwise fall back to AWS SES
        use_brevo = bool(BREVO_API_KEY)
        
        if not use_brevo and not ses_client:
            return jsonify({
                'success': False, 
                'error': 'Email service not configured. Please set BREVO_API_KEY (recommended) or AWS SES credentials.'
            }), 500
        
        # Create HTML body
        html_body = f"""
        <html>
        <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333; background-color: #f5f5f5;">
            <div style="max-width: 600px; margin: 0 auto; padding: 20px;">
                <div style="background: white; border-radius: 10px; padding: 30px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                    <h1 style="color: #667eea; margin-top: 0; text-align: center;">🏀 Shot Sync</h1>
                    <h2 style="color: #333; text-align: center; font-size: 24px;">Thank You for Using Shot Sync!</h2>
                    
                    <p style="font-size: 16px;">Hi {firstName},</p>
                    <p>We're excited to share your personalized shot analysis results with you. Here's everything you need to improve your basketball shooting form:</p>
                    
                    <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 25px; border-radius: 10px; margin: 30px 0; text-align: center;">
                        <h2 style="color: white; margin: 0; font-size: 36px;">Overall Score: {overallScore}%</h2>
                    </div>
                    
                    <h3 style="color: #333; margin-top: 30px;">Your Shot Analysis Graph</h3>
                    <p style="color: #666; font-size: 14px;">This graph shows how your shot form compares to the benchmark throughout your shooting motion.</p>
                    <img src="data:image/png;base64,{chartImage.split(',')[1] if ',' in chartImage else chartImage}" alt="Shot Analysis Chart" style="max-width: 100%; height: auto; border-radius: 10px; margin: 20px 0; border: 2px solid #e0e0e0;">
                    
                    <h3 style="color: #333; margin-top: 30px;">Feedback & Recommendations</h3>
                    <div style="background: #f8f9fa; padding: 20px; border-radius: 10px; margin: 20px 0; border-left: 4px solid #667eea;">
                        <pre style="white-space: pre-wrap; font-family: Arial, sans-serif; margin: 0; color: #333;">{feedback}</pre>
                    </div>
                    
                    <div style="background: #f0f7ff; padding: 20px; border-radius: 10px; margin: 30px 0; text-align: center;">
                        <p style="margin: 0; font-size: 16px; color: #333;"><strong>Keep practicing!</strong> Every shot is an opportunity to improve.</p>
                    </div>
                    
                    <p style="margin-top: 30px; color: #666; font-size: 14px;">We hope this analysis helps you take your game to the next level!</p>
                    <p style="margin-top: 20px;">Best regards,<br><strong>The Shot Sync Team</strong></p>
                    
                    <hr style="border: none; border-top: 1px solid #e0e0e0; margin: 30px 0;">
                    <p style="text-align: center; color: #999; font-size: 12px;">Shot Sync - Your Basketball Shot Analysis Partner</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        # Send email via Brevo (preferred) or AWS SES
        try:
            if use_brevo:
                # Send via Brevo API
                brevo_url = 'https://api.brevo.com/v3/smtp/email'
                headers = {
                    'accept': 'application/json',
                    'api-key': BREVO_API_KEY,
                    'content-type': 'application/json'
                }
                
                payload = {
                    'sender': {
                        'name': BREVO_SENDER_NAME,
                        'email': BREVO_SENDER_EMAIL
                    },
                    'to': [{'email': email, 'name': f'{firstName} {lastName}'}],
                    'subject': f'Your Shot Sync Analysis Results - {firstName}!',
                    'htmlContent': html_body
                }
                
                response = requests.post(brevo_url, json=payload, headers=headers)
                
                if response.status_code == 201:
                    return jsonify({
                        'success': True,
                        'message': 'Email sent successfully via Brevo',
                        'message_id': response.json().get('messageId', '')
                    })
                else:
                    return jsonify({
                        'success': False,
                        'error': f'Brevo API error: {response.status_code} - {response.text}'
                    }), 500
            else:
                # Send via AWS SES (fallback)
                response = ses_client.send_email(
                    Source=FROM_EMAIL,
                    Destination={'ToAddresses': [email]},
                    Message={
                        'Subject': {'Data': f'Your Shot Sync Analysis Results - {firstName}!', 'Charset': 'UTF-8'},
                        'Body': {
                            'Html': {'Data': html_body, 'Charset': 'UTF-8'}
                        }
                    }
                )
                
                return jsonify({
                    'success': True,
                    'message': 'Email sent successfully via AWS SES',
                    'message_id': response['MessageId']
                })
        except ClientError as e:
            error_code = e.response['Error']['Code']
            error_message = e.response['Error']['Message']
            return jsonify({
                'success': False,
                'error': f'AWS SES error ({error_code}): {error_message}'
            }), 500
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Failed to send email: {str(e)}'
            }), 500
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ====================== SHOT TRACKER DETECTION ======================

    # Using only YOLOv8 tracker state from AI-Basketball-Shot-Detection-Tracker

# Global detector instance - initialized the same way as original

# Frame queue for feeding frames to ShotDetectorWeb
frame_queue = None
frame_queue_lock = threading.Lock()

class FrameFeeder:
    """Custom VideoCapture-like class that feeds frames from API to ShotDetectorWeb"""
    def __init__(self):
        self.frame_queue = []
        self.lock = threading.Lock()
        self.current_frame = None
    
    def read(self):
        """Read a frame from the queue - matches cv2.VideoCapture.read() interface"""
        with self.lock:
            if self.frame_queue:
                frame = self.frame_queue.pop(0)
                self.current_frame = frame.copy()  # Keep a copy
                return True, frame
            elif self.current_frame is not None:
                # Return last frame if queue is empty (keep processing same frame)
                return True, self.current_frame.copy()
            else:
                # Return black frame if no frames available (detector will wait)
                return True, np.zeros((480, 640, 3), dtype=np.uint8)
    
    def set(self, prop, value):
        """Dummy method to match cv2.VideoCapture interface"""
        pass
    
    def release(self):
        """Release resources"""
        with self.lock:
            self.frame_queue = []
            self.current_frame = None
    
    def push_frame(self, frame):
        """Push a frame into the queue from API"""
        with self.lock:
            # Keep only last 5 frames to avoid memory issues
            if len(self.frame_queue) > 5:
                self.frame_queue.pop(0)
            self.frame_queue.append(frame.copy())
            self.current_frame = frame

def initialize_shot_detector():
    """Initialize detector EXACTLY as original does (line 1832: detector = ShotDetectorWeb(...))"""
    global frame_queue
    if not YOLOV8_AVAILABLE:
        return False
    
    # Use the original module's detector variable - initialize it the SAME way
    if hasattr(tracker_module, 'detector') and tracker_module.detector is not None:
        return True  # Already initialized
    
    try:
        # Create frame feeder that acts like VideoCapture
        frame_queue = FrameFeeder()
        
        # Monkey-patch sys.exit to prevent it from killing Flask
        import sys
        original_exit = sys.exit
        def safe_exit(code=0):
            if code != 0:
                raise Exception(f"ShotDetectorWeb tried to exit with code {code}")
            original_exit(code)
        sys.exit = safe_exit
        
        try:
            # Initialize EXACTLY as original (line 1832): ShotDetectorWeb(video_path=video_path, use_webcam=False)
            import tempfile
            import cv2
            
            dummy_video = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
            dummy_video.close()
            
            # Create minimal valid video file
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(dummy_video.name, fourcc, 20.0, (640, 480))
            if out.isOpened():
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                for _ in range(10):
                    out.write(frame)
                out.release()
            
            # Initialize EXACTLY as original does - use the original module's detector variable
            # BUT: Stop the processing thread first, replace cap, then restart
            tracker_module.detector = ShotDetectorWeb(video_path=dummy_video.name, use_webcam=False)
            
            # Stop the processing thread temporarily
            tracker_module.detector.running = False
            if tracker_module.detector.processing_thread.is_alive():
                tracker_module.detector.processing_thread.join(timeout=1.0)
            
            # Replace VideoCapture with frame feeder
            original_cap = tracker_module.detector.cap
            tracker_module.detector.cap = frame_queue
            if original_cap:
                original_cap.release()  # Release the dummy video capture
            
            # Restart the processing thread - it will now read from frame_queue
            tracker_module.detector.running = True
            tracker_module.detector.processing_thread = threading.Thread(target=tracker_module.detector.process_video, daemon=True)
            tracker_module.detector.processing_thread.start()
            
            print("✓ ShotDetectorWeb initialized EXACTLY as original - using original module's detector")
            
            # Clean up dummy file
            try:
                if os.path.exists(dummy_video.name):
                    os.unlink(dummy_video.name)
            except:
                pass
            
            return True
        finally:
            # Restore original sys.exit
            sys.exit = original_exit
                
    except Exception as e:
        print(f"✗ Warning: Could not initialize ShotDetectorWeb: {e}")
        import traceback
        traceback.print_exc()
        return False

# DON'T initialize on import - initialize lazily when first needed
# This prevents sys.exit from killing Flask during startup

def detect_ball_hsv_fallback(frame):
    """
    HSV-based color detection for basketball (fallback when YOLO fails)
    Detects orange/red basketball colors
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    height, width = frame.shape[:2]
    
    # Orange range: Hue 10-30, Saturation > 50%, Value > 40%
    # Red range: Hue 0-10 or 170-180, Saturation > 60%, Value > 50%
    orange_lower = np.array([10, 128, 102])  # HSV: [10, 50%, 40%]
    orange_upper = np.array([30, 255, 255])
    
    red_lower1 = np.array([0, 153, 128])      # HSV: [0, 60%, 50%]
    red_upper1 = np.array([10, 255, 255])
    red_lower2 = np.array([170, 153, 128])
    red_upper2 = np.array([180, 255, 255])
    
    # Create masks for orange and red
    orange_mask = cv2.inRange(hsv, orange_lower, orange_upper)
    red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
    red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
    ball_mask = cv2.bitwise_or(orange_mask, cv2.bitwise_or(red_mask1, red_mask2))
    
    # Find contours
    contours, _ = cv2.findContours(ball_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find largest contour (likely the ball)
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        # Filter by size (reasonable ball size)
        if 50 < area < 5000:  # Ball should be between 50-5000 pixels
            (x, y), radius = cv2.minEnclosingCircle(largest_contour)
            if 5 < radius < 120:  # Reasonable radius
                return True, int(x), int(y), int(radius)
    
    return False, 0, 0, 0

def detect_rim_brightness_fallback(frame):
    """
    Brightness-based detection for rim (fallback when YOLO fails)
    Detects bright white/metallic rim
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = frame.shape[:2]
    
    # Look for bright regions in upper portion of frame (rim is usually at top)
    roi_top = int(height * 0.1)
    roi_bottom = int(height * 0.6)
    roi = gray[roi_top:roi_bottom, :]
    
    # Threshold for bright white/metallic (value > 70% of 255 = 178)
    _, bright_mask = cv2.threshold(roi, 178, 255, cv2.THRESH_BINARY)
    
    # Find contours
    contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find largest bright contour in upper region
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        # Filter by size (rim should be reasonably sized)
        if 200 < area < 20000:  # Rim should be between 200-20000 pixels
            (x, y), radius = cv2.minEnclosingCircle(largest_contour)
            y += roi_top  # Adjust y coordinate for ROI offset
            if 10 < radius < 150:  # Reasonable radius
                return True, int(x), int(y), int(radius)
    
    return False, 0, 0, 0

def detect_ball_and_rim_yolo8(frame):
    """
    Use the original detector EXACTLY as it works in the other window
    Use tracker_module.detector.get_frame() and get_stats() - same as original routes
    """
    # Check if tracker_module is available
    if not YOLOV8_AVAILABLE or 'tracker_module' not in globals():
        return None
    
    # Lazy initialization - only initialize when first needed
    if not hasattr(tracker_module, 'detector') or tracker_module.detector is None:
        initialize_shot_detector()
    
    if not hasattr(tracker_module, 'detector') or tracker_module.detector is None or frame_queue is None:
        return None
    
    try:
        detector = tracker_module.detector
        
        # Feed frame into detector (via frame feeder)
        # The detector's process_video() background thread reads from cap.read() continuously
        frame_queue.push_frame(frame)
        
        # Wait for detector to process the frame
        # The detector's process_video() loop will read this frame and process it
        # IMPORTANT: The detector needs time to:
        # 1. Read frame from FrameFeeder
        # 2. Run YOLO detection
        # 3. Draw visualizations (yellow lines, corner rectangles, shot counter)
        # 4. Store in current_frame
        import time
        initial_frame_count = detector.frame_count
        # Wait longer for processing - detector needs time to draw visualizations
        for _ in range(100):  # Check 100 times over 1 second
            time.sleep(0.01)
            if detector.frame_count > initial_frame_count:
                # Frame was processed, but wait a bit more for visualizations to be drawn
                time.sleep(0.05)  # Extra 50ms for visualization drawing
                break  # Frame was processed
        
        # Use the original detector EXACTLY as original routes do:
        # - tracker_module.detector.get_frame() (line 1770 in original)
        # - tracker_module.detector.get_stats() (line 1781 in original)
        
        # Get processed frame with all visualizations (exactly as original route does)
        # The detector's process_video() loop has already drawn:
        # - Yellow lines from rim to player (cv2.line with color (0, 255, 255))
        # - Corner rectangles around ball and rim (cvzone.cornerRect)
        # - Shot counter and make/miss overlay (display_score method)
        frame_bytes = detector.get_frame()
        if frame_bytes:
            # Decode to get the frame with all visualizations
            nparr = np.frombuffer(frame_bytes, np.uint8)
            processed_frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if processed_frame is None:
                # Fallback if decoding fails
                processed_frame = frame.copy()
        else:
            # If get_frame() returns None, use original frame (detector hasn't processed yet)
            processed_frame = frame.copy()
        
        # Get stats using detector's get_stats() method (exactly as original route line 1781)
        stats = detector.get_stats()
        
        # Extract detection info from detector state (same as original)
        ball_detected = len(detector.ball_pos) > 0
        ball_x, ball_y, ball_radius = 0, 0, 0
        ball_box = None
        if detector.ball_pos:
            latest_ball = detector.ball_pos[-1]
            ball_x, ball_y = latest_ball[0]
            ball_radius = max(latest_ball[2], latest_ball[3]) // 2
            ball_box = [ball_x - latest_ball[2]//2, ball_y - latest_ball[3]//2,
                       ball_x + latest_ball[2]//2, ball_y + latest_ball[3]//2]
        
        rim_detected = len(detector.hoop_pos) > 0
        rim_x, rim_y, rim_radius = 0, 0, 0
        rim_box = None
        if detector.hoop_pos:
            latest_rim = detector.hoop_pos[-1]
            rim_x, rim_y = latest_rim[0]
            rim_radius = max(latest_rim[2], latest_rim[3]) // 2
            rim_box = [rim_x - latest_rim[2]//2, rim_y - latest_rim[3]//2,
                      rim_x + latest_rim[2]//2, rim_y + latest_rim[3]//2]
        
        # Get shot result from overlay_text (exactly as original)
        shot_result = None
        if detector.overlay_text == "Make":
                                    shot_result = 'make'
        elif detector.overlay_text == "Miss":
                                    shot_result = 'miss'
                                
        # Encode processed frame
        _, buffer = cv2.imencode('.jpg', processed_frame)
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            'ball_detected': ball_detected,
            'ball_x': ball_x,
            'ball_y': ball_y,
            'ball_radius': ball_radius,
            'ball_box': ball_box,
            'rim_detected': rim_detected,
            'rim_x': rim_x,
            'rim_y': rim_y,
            'rim_radius': rim_radius,
            'rim_box': rim_box,
            'shot_result': shot_result,
            'makes': stats['makes'],
            'attempts': stats['attempts'],
            'processed_frame': frame_base64
        }
    except Exception as e:
        print(f"ShotDetectorWeb detection error: {e}")
        import traceback
        traceback.print_exc()
        return None

def detect_ball_and_rim(frame):
    """
    Use ShotDetectorWeb class directly from AI-Basketball-Shot-Detection-Tracker
    This is the primary and only detection method - uses the original code without modifications
    """
    # Use original detector (AI-Basketball-Shot-Detection-Tracker) - same as original
    if YOLOV8_AVAILABLE and hasattr(tracker_module, 'detector') and tracker_module.detector is not None:
        result = detect_ball_and_rim_yolo8(frame)
        if result:
            return result
    
    # If ShotDetectorWeb not available, return empty detection
        return {
        'ball_detected': False,
        'ball_x': 0, 'ball_y': 0, 'ball_radius': 0,
        'rim_detected': False,
        'rim_x': 0, 'rim_y': 0, 'rim_radius': 0,
        'shot_result': None,
        'makes': 0,
        'attempts': 0
    }
    
    # Using only AI-Basketball-Shot-Detection-Tracker (YOLOv8)

# Shot detection is now handled inside detect_ball_and_rim_yolo8 (AI-Basketball-Shot-Detection-Tracker approach)

# Use ORIGINAL routes from AI-Basketball-Shot-Detection-Tracker - NO MODIFICATIONS
# The original code has these routes defined in tracker_module.app
# We'll proxy them to our app
if YOLOV8_AVAILABLE and tracker_module:
    # Get the original Flask app from the module
    original_app = tracker_module.app
    
    # Register original routes by copying them
    @app.route('/api/upload', methods=['POST'])
    def upload_file():
        """ORIGINAL upload route - EXACT COPY from shot_detector_web_simple.py"""
        if 'video' not in request.files:
            return jsonify({'success': False, 'message': 'No file provided'}), 400
        
        file = request.files['video']
        
        if file.filename == '':
            return jsonify({'success': False, 'message': 'No file selected'}), 400
        
        if file and tracker_module.allowed_file(file.filename):
            from werkzeug.utils import secure_filename
            filename = secure_filename(file.filename)
            timestamp = str(int(time.time()))
            name, ext = os.path.splitext(filename)
            filename = f"{name}_{timestamp}{ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            try:
                file.save(filepath)
                
                # Initialize detector if it's None, or switch video if already running
                # EXACT COPY from original shot_detector_web_simple.py line 1792-1832
                if tracker_module.detector is None:
                    # Monkey-patch sys.exit during initialization
                    import sys
                    original_exit = sys.exit
                    def safe_exit(code=0):
                        if code != 0:
                            raise Exception(f"ShotDetectorWeb tried to exit with code {code}")
                        original_exit(code)
                    sys.exit = safe_exit
                    try:
                        tracker_module.detector = ShotDetectorWeb(video_path=filepath, use_webcam=False)
                        print(f"✓ ShotDetectorWeb initialized with uploaded video: {filepath}")
                    finally:
                        sys.exit = original_exit  # Restore sys.exit
                else:
                    if tracker_module.detector.switch_video(filepath):
                        print(f"✓ ShotDetectorWeb switched video to: {filepath}")
                    else:
                        return jsonify({'success': False, 'message': 'Failed to load video'}), 500
                
                return jsonify({'success': True, 'message': 'Video uploaded and processing started'})
            except Exception as e:
                print(f"Error during video upload or detector initialization: {e}")
                import traceback
                traceback.print_exc()
                return jsonify({'success': False, 'message': f'Error saving file or initializing detector: {str(e)}'}), 500
        else:
            return jsonify({'success': False, 'message': 'Invalid file type. Please upload MP4, AVI, MOV, MKV, or WEBM'}), 400
    
    @app.route('/api/video_feed')
    def video_feed():
        """ORIGINAL video_feed route - EXACT COPY"""
        if tracker_module.detector is None:
            # Return placeholder if detector not initialized
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder, "Upload a video to start", (100, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            _, buffer = cv2.imencode('.jpg', placeholder)
            from flask import Response
            return Response(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n', 
                          mimetype='multipart/x-mixed-replace; boundary=frame')
        def generate():
            while True:
                frame = tracker_module.detector.get_frame()
                if frame:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
                else:
                    time.sleep(0.1)
        from flask import Response
        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')
    
    @app.route('/api/stats')
    def stats():
        """ORIGINAL stats route - EXACT COPY"""
        if tracker_module.detector is None:
            return jsonify({'makes': 0, 'attempts': 0, 'overlay_text': 'Waiting...', 'overlay_color': [0, 0, 0], 'heatmap': []})
        return jsonify(tracker_module.detector.get_stats())

@app.route('/api/detect_shot', methods=['POST'])
def detect_shot():
    """Compatibility endpoint - uses ORIGINAL detector EXACTLY as original code"""
    try:
        # Check if original detector exists - it's initialized when video is uploaded
        if not YOLOV8_AVAILABLE or not tracker_module:
            return jsonify({'error': 'AI-Basketball-Shot-Detection-Tracker not available'}), 500
        
        # Use original detector variable - EXACTLY as original code does
        if not hasattr(tracker_module, 'detector') or tracker_module.detector is None:
            return jsonify({'error': 'Detector not initialized. Upload a video first.'}), 500
        
        # Use original detector - NO MODIFICATIONS
        detector = tracker_module.detector
        
        # Use original get_frame() - EXACT COPY from original /video_feed route
        frame_bytes = detector.get_frame()
        if not frame_bytes:
            return jsonify({'error': 'No frame available'}), 500
        
        # Use original get_stats() - EXACT COPY from original /stats route  
        stats = detector.get_stats()
        
        # Extract info from detector state (same as original code does)
        ball_detected = len(detector.ball_pos) > 0
        ball_x, ball_y, ball_radius = 0, 0, 0
        ball_box = None
        if detector.ball_pos:
            latest_ball = detector.ball_pos[-1]
            ball_x, ball_y = latest_ball[0]
            ball_radius = max(latest_ball[2], latest_ball[3]) // 2
            ball_box = [ball_x - latest_ball[2]//2, ball_y - latest_ball[3]//2,
                       ball_x + latest_ball[2]//2, ball_y + latest_ball[3]//2]
        
        rim_detected = len(detector.hoop_pos) > 0
        rim_x, rim_y, rim_radius = 0, 0, 0
        rim_box = None
        if detector.hoop_pos:
            latest_rim = detector.hoop_pos[-1]
            rim_x, rim_y = latest_rim[0]
            rim_radius = max(latest_rim[2], latest_rim[3]) // 2
            rim_box = [rim_x - latest_rim[2]//2, rim_y - latest_rim[3]//2,
                      rim_x + latest_rim[2]//2, rim_y + latest_rim[3]//2]
        
        shot_result = None
        if detector.overlay_text == "Make":
                            shot_result = 'make'
        elif detector.overlay_text == "Miss":
                            shot_result = 'miss'
                        
        # Frame is already JPEG bytes from get_frame() - encode to base64
        frame_base64 = base64.b64encode(frame_bytes).decode('utf-8')
        
        return jsonify({
            'success': True,
            'tracker': 'AI-Basketball-Shot-Detection-Tracker (YOLOv8)',
            'ball_detected': ball_detected,
            'ball_x': ball_x,
            'ball_y': ball_y,
            'ball_radius': ball_radius,
            'ball_box': ball_box,
            'rim_detected': rim_detected,
            'rim_x': rim_x,
            'rim_y': rim_y,
            'rim_radius': rim_radius,
            'rim_box': rim_box,
            'shot_result': shot_result,
            'makes': stats['makes'],
            'attempts': stats['attempts'],
            'processed_frame': frame_base64  # Frame with ALL original visualizations
        })
    except Exception as e:
        print(f"Error in detect_shot: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/reset_shot_tracker', methods=['POST'])
def reset_shot_tracker():
    """Reset shot tracker state - use original detector"""
    if hasattr(tracker_module, 'detector') and tracker_module.detector:
        detector = tracker_module.detector
        detector.ball_pos = []
        detector.hoop_pos = []
        detector.frame_count = 0
        detector.makes = 0
        detector.attempts = 0
        detector.up = False
        detector.down = False
        detector.up_frame = 0
        detector.down_frame = 0
        detector.overlay_text = "Waiting..."
        detector.overlay_color = (0, 0, 0)
        detector.shot_heatmap = []
    return jsonify({'success': True})

@app.route('/api/get_shot_heatmap_data', methods=['POST'])
def get_shot_heatmap_data():
    """Get shot locations for heatmap visualization from ShotDetectorWeb."""
    try:
        data = request.json or {}
        start_date = data.get('start_date')
        end_date = data.get('end_date')
        
        # Get heatmap data from original detector (same as original)
        if hasattr(tracker_module, 'detector') and tracker_module.detector:
            # Use original detector's get_stats() method which includes heatmap (same as original)
            stats = tracker_module.detector.get_stats()
            heatmap_data = stats.get('heatmap', [])
            
            # Convert to format expected by frontend
            # ShotDetectorWeb stores: {'x': normalized_x, 'y': court_y, 'is_make': is_make}
            shots = []
            for idx, shot in enumerate(heatmap_data):
                shots.append({
                    'x': shot.get('x', 0.5),
                    'y': shot.get('y', 0.5),
                    'timestamp': time.time() - (len(heatmap_data) - idx) * 60,  # Approximate timestamps
                    'result': 'make' if shot.get('is_make', False) else 'miss'
                })
            
            # Filter by date range if provided
            filtered_shots = shots
            if start_date and end_date:
                try:
                    start_ts = time.mktime(time.strptime(start_date, '%Y-%m-%d'))
                    end_ts = time.mktime(time.strptime(end_date, '%Y-%m-%d')) + 86400
                    filtered_shots = [
                        shot for shot in shots
                        if start_ts <= shot['timestamp'] <= end_ts
                    ]
                except:
                    # If date parsing fails, return all shots
                    filtered_shots = shots
        else:
            filtered_shots = []
        
        return jsonify({
            'success': True,
            'shots': filtered_shots
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# Serve root static files (CSS, JS, images for landing page) - must be after API routes
@app.route('/<path:filename>')
def root_static(filename):
    """Serve static files from project root (for landing page)"""
    # Only serve specific file types to avoid conflicts with API routes
    static_extensions = ('.css', '.js', '.png', '.jpg', '.jpeg', '.webp', '.svg', '.mov', '.mp4', '.ico')
    if filename.endswith(static_extensions):
        try:
            return send_from_directory(str(project_root), filename)
        except:
            from flask import abort
            abort(404)
    else:
        from flask import abort
        abort(404)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    app.run(debug=True, host='0.0.0.0', port=port)
