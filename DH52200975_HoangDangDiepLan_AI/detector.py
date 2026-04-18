import mediapipe as mp
import numpy as np
from scipy.spatial import distance
from pathlib import Path
import time
import urllib.request
from ultralytics import YOLO
from typing import List, Tuple, Optional
from config import Config

FRAME_RATE = 30


class FaceLandmarkDetector:
    def __init__(self):
        self.detector = self._initialize_detector()

    def _initialize_detector(self):
        task_file = Path(__file__).parent / "face_landmarker.task"
        if not task_file.exists():
            urllib.request.urlretrieve(Config.FACE_MODEL_URL, task_file)

        from mediapipe.tasks.python import vision
        from mediapipe.tasks import python as mp_python

        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        landmarker = vision.FaceLandmarker.create_from_options(options)

        def detect_landmarks(rgb_image):
            timestamp = int(time.time() * 1000)
            output = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image), timestamp
            )
            return output.face_landmarks[0] if output.face_landmarks else None

        return detect_landmarks

    def detect(self, rgb_frame):
        return self.detector(rgb_frame)

    @staticmethod
    def calculate_eye_aspect_ratio(landmarks, eye_indices):
        points = [np.array([landmarks[i].x, landmarks[i].y]) for i in eye_indices]
        vertical_1 = distance.euclidean(points[1], points[5])
        vertical_2 = distance.euclidean(points[2], points[4])
        horizontal = distance.euclidean(points[0], points[3])
        return (vertical_1 + vertical_2) / (2.0 * horizontal) if horizontal != 0 else 0.0

    @staticmethod
    def calculate_mouth_aspect_ratio(landmarks):
        top = np.array([landmarks[Config.MOUTH_TOP_INDEX].x, landmarks[Config.MOUTH_TOP_INDEX].y])
        bottom = np.array([landmarks[Config.MOUTH_BOTTOM_INDEX].x, landmarks[Config.MOUTH_BOTTOM_INDEX].y])
        left = np.array([landmarks[Config.MOUTH_LEFT_INDEX].x, landmarks[Config.MOUTH_LEFT_INDEX].y])
        right = np.array([landmarks[Config.MOUTH_RIGHT_INDEX].x, landmarks[Config.MOUTH_RIGHT_INDEX].y])
        vertical = distance.euclidean(top, bottom)
        horizontal = distance.euclidean(left, right)
        return vertical / horizontal if horizontal != 0 else 0.0


class HandGestureDetector:
    HAND_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    FINGER_TIP_INDICES = [4, 8, 12, 16, 20]
    ALL_HAND_INDICES = list(range(21))

    def __init__(self):
        from mediapipe.tasks.python import vision
        from mediapipe.tasks import python as mp_python

        task_file = Path(__file__).parent / "hand_landmarker.task"
        if not task_file.exists():
            urllib.request.urlretrieve(self.HAND_MODEL_URL, task_file)

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(task_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(
        self,
        rgb_frame,
        mouth_position: Optional[Tuple[float, float]],
        left_eye_position: Optional[Tuple[float, float]],
        right_eye_position: Optional[Tuple[float, float]],
        face_width_ratio: float,
    ) -> Tuple[bool, bool]:
        timestamp = int(time.time() * 1000)
        output = self.detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame), timestamp
        )
        if not output.hand_landmarks:
            return False, False

        mouth_radius = face_width_ratio * 0.7
        eye_radius = face_width_ratio * 0.7

        hand_near_mouth = False
        hand_near_eyes = False

        for hand_landmarks in output.hand_landmarks:
            if mouth_position and not hand_near_mouth:
                mx, my = mouth_position
                for tip_index in self.FINGER_TIP_INDICES:
                    point = hand_landmarks[tip_index]
                    distance_to_mouth = ((point.x - mx) ** 2 + (point.y - my) ** 2) ** 0.5
                    if distance_to_mouth < mouth_radius:
                        hand_near_mouth = True
                        break

            if not hand_near_eyes:
                for point_index in self.ALL_HAND_INDICES:
                    point = hand_landmarks[point_index]

                    if left_eye_position:
                        lx, ly = left_eye_position
                        distance_to_left_eye = ((point.x - lx) ** 2 + (point.y - ly) ** 2) ** 0.5
                        if distance_to_left_eye < eye_radius:
                            hand_near_eyes = True
                            break

                    if right_eye_position and not hand_near_eyes:
                        rx, ry = right_eye_position
                        distance_to_right_eye = ((point.x - rx) ** 2 + (point.y - ry) ** 2) ** 0.5
                        if distance_to_right_eye < eye_radius:
                            hand_near_eyes = True
                            break

        return hand_near_mouth, hand_near_eyes


class ObjectDetector:
    def __init__(self, weights_path=Config.YOLO_WEIGHTS_PATH):
        self.model = YOLO(weights_path)

    def detect(self, frame) -> Tuple[List[str], List[Tuple]]:
        base_confidence = min(Config.MIN_CONFIDENCE_THRESHOLDS.values())
        results = self.model(frame, verbose=False, conf=base_confidence)

        target_labels = set(Config.LABEL_TO_MESSAGE) | {"awake", "TinhTao"}
        detected_labels, bounding_boxes = [], []

        for detection_result in results:
            for box in detection_result.boxes:
                class_index = int(box.cls[0])
                label = self.model.names[class_index]
                confidence = float(box.conf[0])
                threshold = Config.MIN_CONFIDENCE_THRESHOLDS.get(label, 0.25)

                if label in target_labels and confidence >= threshold:
                    detected_labels.append(label)
                    bounding_boxes.append((box.xyxy[0].cpu().numpy(), label, confidence))

        if Config.YAWN_INDICATORS.intersection(detected_labels):
            detected_labels = [l for l in detected_labels if l != "distracted"]
            bounding_boxes = [(b, lbl, c) for b, lbl, c in bounding_boxes if lbl != "distracted"]

        return detected_labels, bounding_boxes
