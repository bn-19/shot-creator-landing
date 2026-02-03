import os

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

if load_dotenv:
    load_dotenv()


def _csv_set(value, default):
    raw = value or default
    return {item.strip().lower() for item in raw.split(',') if item.strip()}


def _csv_int_list(value, default):
    raw = value or default
    items = []
    for item in raw.split(','):
        item = item.strip()
        if not item:
            continue
        try:
            items.append(int(item))
        except ValueError:
            continue
    return items


class Config:
    # AWS S3
    AWS_ACCESS_KEY_ID = os.getenv('AWS_ACCESS_KEY_ID')
    AWS_SECRET_ACCESS_KEY = os.getenv('AWS_SECRET_ACCESS_KEY')
    AWS_REGION = os.getenv('AWS_REGION', 'us-west-2')
    S3_TRAINING_BUCKET = os.getenv('S3_TRAINING_BUCKET', 'shotlab-training-data')

    # Data collection settings
    COLLECT_TRAINING_DATA = os.getenv('COLLECT_TRAINING_DATA', 'true').lower() == 'true'
    FRAME_SAVE_FREQUENCY = int(os.getenv('FRAME_SAVE_FREQUENCY', '3'))

    # Privacy
    BLUR_FACES = os.getenv('SHOTLAB_BLUR_FACES', '0') == '1'
    BLUR_FACES_STRENGTH = int(os.getenv('SHOTLAB_BLUR_FACES_STRENGTH', '25'))

    # Roboflow
    ROBOFLOW_API_KEY = os.getenv('ROBOFLOW_API_KEY')
    ROBOFLOW_WORKSPACE = os.getenv('ROBOFLOW_WORKSPACE', 'basketball-universe')
    ROBOFLOW_PROJECT = os.getenv('ROBOFLOW_PROJECT', 'basketball-detection')
    ROBOFLOW_VERSION = int(os.getenv('ROBOFLOW_VERSION', '1'))
    ROBOFLOW_CONFIDENCE = int(os.getenv('ROBOFLOW_CONFIDENCE', '30'))
    ROBOFLOW_OVERLAP = int(os.getenv('ROBOFLOW_OVERLAP', '50'))
    ROBOFLOW_BALL_CLASSES = _csv_set(os.getenv('ROBOFLOW_BALL_CLASSES'), 'basketball,ball')
    ROBOFLOW_RIM_CLASSES = _csv_set(os.getenv('ROBOFLOW_RIM_CLASSES'), 'hoop,rim,basket,net,backboard')

    # Ball model fallback
    BALL_MODEL_TYPE = os.getenv('SHOTLAB_BALL_MODEL', 'roboflow').lower()
    BASKETBALL_MODEL = os.getenv('BASKETBALL_MODEL', './models/basketball_best.pt')
    BALL_CONFIDENCE = float(os.getenv('SHOTLAB_BALL_CONFIDENCE', '0.10'))
    BALL_IOU = float(os.getenv('SHOTLAB_BALL_IOU', '0.5'))
    BALL_IMG_SIZE = int(os.getenv('SHOTLAB_BALL_IMG_SIZE', '1280'))
    BALL_MIN_SIZE = int(os.getenv('SHOTLAB_BALL_MIN_SIZE', '8'))
    BALL_MAX_SIZE = int(os.getenv('SHOTLAB_BALL_MAX_SIZE', '150'))
    BALL_ASPECT_MIN = float(os.getenv('SHOTLAB_BALL_ASPECT_MIN', '0.6'))
    BALL_ASPECT_MAX = float(os.getenv('SHOTLAB_BALL_ASPECT_MAX', '1.7'))
    BALL_CLASS_IDS = _csv_int_list(os.getenv('SHOTLAB_BALL_CLASS_IDS'), '32')
    RIM_CLASS_IDS = _csv_int_list(os.getenv('SHOTLAB_RIM_CLASS_IDS'), '')
    LOW_CONF_MIN = float(os.getenv('SHOTLAB_LOW_CONF_MIN', '0.10'))
    LOW_CONF_MAX = float(os.getenv('SHOTLAB_LOW_CONF_MAX', '0.30'))

    # Deduplication
    ENABLE_VIDEO_DEDUPLICATION = os.getenv('ENABLE_VIDEO_DEDUPLICATION', 'true').lower() == 'true'
    VIDEO_HASH_CACHE_FILE = os.getenv('VIDEO_HASH_CACHE_FILE', 'tool/video_hashes.json')

    # Rim detection
    RIM_CONFIDENCE = float(os.getenv('SHOTLAB_RIM_CONFIDENCE', '0.15'))
