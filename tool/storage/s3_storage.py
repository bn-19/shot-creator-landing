import io
import json
import hashlib
import os
from datetime import datetime
from pathlib import Path

import boto3
import cv2
import numpy as np


class ShotLabS3Storage:
    """
    Handle training data storage in AWS S3.

    Bucket structure:
    shotlab-training-data/
      images/{YYYY-MM}/{session_id}_{frame_idx}.jpg
      labels/{YYYY-MM}/{session_id}_{frame_idx}.txt
      metadata/{YYYY-MM}/{session_id}_{frame_idx}.json
      manual_annotations/{YYYY-MM}/{annotation_id}.json
    """

    def __init__(self, bucket_name, aws_access_key=None, aws_secret_key=None, region='us-west-2'):
        self.bucket_name = bucket_name
        if aws_access_key and aws_secret_key:
            self.s3_client = boto3.client(
                's3',
                aws_access_key_id=aws_access_key,
                aws_secret_access_key=aws_secret_key,
                region_name=region
            )
        else:
            self.s3_client = boto3.client('s3', region_name=region)
        self._ensure_bucket_exists(region)
        cache_path = os.getenv('VIDEO_HASH_CACHE_FILE', 'tool/video_hashes.json')
        self.hash_cache_file = Path(cache_path)
        self.processed_hashes = self._load_hash_cache()
        self.enabled = True

    def _load_hash_cache(self):
        if self.hash_cache_file.exists():
            try:
                with open(self.hash_cache_file, 'r') as handle:
                    return json.load(handle)
            except Exception:
                return {}
        return {}

    def _save_hash_cache(self):
        self.hash_cache_file.parent.mkdir(exist_ok=True)
        with open(self.hash_cache_file, 'w') as handle:
            json.dump(self.processed_hashes, handle, indent=2)

    def _ensure_bucket_exists(self, region):
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
        except Exception:
            try:
                if region and region != 'us-east-1':
                    self.s3_client.create_bucket(
                        Bucket=self.bucket_name,
                        CreateBucketConfiguration={'LocationConstraint': region}
                    )
                else:
                    self.s3_client.create_bucket(Bucket=self.bucket_name)
            except Exception as exc:
                print(f"Warning: Could not create/access S3 bucket: {exc}")

    def save_training_frame(self, frame, detections, metadata, session_id, frame_idx):
        try:
            timestamp = datetime.utcnow()
            month_prefix = timestamp.strftime('%Y-%m')
            base_name = f"{session_id}_{frame_idx:06d}"

            img_key = f"images/{month_prefix}/{base_name}.jpg"
            label_key = f"labels/{month_prefix}/{base_name}.txt"
            metadata_key = f"metadata/{month_prefix}/{base_name}.json"

            ok, img_buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                return {'success': False, 'error': 'Failed to encode frame'}

            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=img_key,
                Body=img_buffer.tobytes(),
                ContentType='image/jpeg'
            )

            yolo_annotations = self._convert_to_yolo_format(detections, frame.shape)
            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=label_key,
                Body=yolo_annotations,
                ContentType='text/plain'
            )

            safe_metadata = metadata.copy() if metadata else {}
            safe_metadata.update({
                'session_id': session_id,
                'frame_idx': frame_idx,
                'timestamp': timestamp.isoformat() + 'Z',
                'image_shape': list(frame.shape),
                'detection_count': int(len(detections)) if detections is not None else 0
            })

            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=metadata_key,
                Body=json.dumps(safe_metadata, indent=2),
                ContentType='application/json'
            )

            return {
                'success': True,
                'image_key': img_key,
                'label_key': label_key,
                'metadata_key': metadata_key
            }

        except Exception as exc:
            print(f"Error saving to S3: {exc}")
            return {'success': False, 'error': str(exc)}

    def _convert_to_yolo_format(self, detections, img_shape):
        h, w = img_shape[:2]
        if detections is None:
            return ''

        annotations = []
        if hasattr(detections, 'xyxy'):
            boxes = detections.xyxy
            class_ids = detections.class_id if hasattr(detections, 'class_id') else np.zeros(len(boxes))
            for box, cls in zip(boxes, class_ids):
                x1, y1, x2, y2 = box
                x_center = ((x1 + x2) / 2) / w
                y_center = ((y1 + y2) / 2) / h
                width = (x2 - x1) / w
                height = (y2 - y1) / h
                annotations.append(f"{int(cls)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        elif isinstance(detections, list):
            for det in detections:
                if 'bbox' in det:
                    x1, y1, x2, y2 = det['bbox']
                    cls = det.get('class', 0)
                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    width = (x2 - x1) / w
                    height = (y2 - y1) / h
                    annotations.append(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        return '\n'.join(annotations)

    def save_manual_annotation(self, annotation_data):
        try:
            timestamp = datetime.utcnow()
            month_prefix = timestamp.strftime('%Y-%m')
            annotation_id = f"manual_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}"
            key = f"manual_annotations/{month_prefix}/{annotation_id}.json"

            payload = annotation_data.copy() if annotation_data else {}
            payload.setdefault('timestamp', timestamp.isoformat() + 'Z')

            self.s3_client.put_object(
                Bucket=self.bucket_name,
                Key=key,
                Body=json.dumps(payload, indent=2),
                ContentType='application/json'
            )
            return {'success': True, 'key': key}
        except Exception as exc:
            print(f"Error saving manual annotation: {exc}")
            return {'success': False, 'error': str(exc)}

    def compute_video_hash(self, video_path):
        sha256 = hashlib.sha256()
        with open(video_path, 'rb') as handle:
            for chunk in iter(lambda: handle.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()

    def is_video_processed(self, video_path, session_id=None):
        video_hash = self.compute_video_hash(video_path)
        if video_hash in self.processed_hashes:
            info = self.processed_hashes[video_hash]
            info['process_count'] = int(info.get('process_count', 1)) + 1
            info['last_processed'] = datetime.utcnow().isoformat() + 'Z'
            if session_id:
                info.setdefault('session_ids', []).append(session_id)
            self.processed_hashes[video_hash] = info
            self._save_hash_cache()
            print("Duplicate video detected; skipping S3 uploads.")
            print(f"  Hash: {video_hash[:16]}...")
            print(f"  First processed: {info.get('first_processed')}")
            print(f"  Times processed: {info.get('process_count', 1)}")
            return True, video_hash
        return False, video_hash

    def mark_video_processed(self, video_path, video_hash=None, session_id=None):
        if video_hash is None:
            video_hash = self.compute_video_hash(video_path)
        if video_hash not in self.processed_hashes:
            self.processed_hashes[video_hash] = {
                'video_name': Path(video_path).name,
                'first_processed': datetime.utcnow().isoformat() + 'Z',
                'process_count': 1,
                'session_ids': [session_id] if session_id else []
            }
        else:
            self.processed_hashes[video_hash]['process_count'] += 1
            if session_id:
                self.processed_hashes[video_hash].setdefault('session_ids', []).append(session_id)
        self._save_hash_cache()
        print(f"Marked video as processed: {video_hash[:16]}...")

    def get_collection_stats(self):
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket_name,
                Prefix='images/'
            )
            contents = response.get('Contents', [])
            total_images = response.get('KeyCount', 0)
            total_size_gb = sum(obj.get('Size', 0) for obj in contents) / 1e9
            return {
                'total_images': total_images,
                'total_size_gb': round(total_size_gb, 2),
                'estimated_monthly_cost_usd': round(total_size_gb * 0.023, 2)
            }
        except Exception as exc:
            return {'error': str(exc)}
