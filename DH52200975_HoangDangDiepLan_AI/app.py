import cv2
import traceback
from typing import Dict
from config import Config, FrameAnalysis
from detector import FaceLandmarkDetector, HandGestureDetector, ObjectDetector
from video_renderer import VideoFrameRenderer


class CameraMonitor:
    def __init__(self):
        self.face_detector = FaceLandmarkDetector()
        self.hand_detector = HandGestureDetector()
        self.object_detector = ObjectDetector()
        self.frame_renderer = VideoFrameRenderer()
        self.frame_counters: Dict[str, int] = {}
        self.camera = None

    def _initialize_camera(self):
        self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.camera.isOpened():
            raise RuntimeError("Không mở được camera.")
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)

    FRAME_TOLERANCE = 4

    def _update_counters(self, analysis: FrameAnalysis):
        if analysis.has_face:
            self.frame_counters["eye"] = self.frame_counters.get("eye", 0) + 1 if analysis.eyes_closed else 0
            self.frame_counters["mouth"] = self.frame_counters.get("mouth", 0) + 1 if analysis.mouth_open else 0
            self.frame_counters["face_loss"] = 0
            self.frame_counters["_eye_miss"] = 0
            self.frame_counters["_mouth_miss"] = 0
        else:
            self.frame_counters["_eye_miss"] = self.frame_counters.get("_eye_miss", 0) + 1
            self.frame_counters["_mouth_miss"] = self.frame_counters.get("_mouth_miss", 0) + 1
            if self.frame_counters["_eye_miss"] > self.FRAME_TOLERANCE:
                self.frame_counters["eye"] = 0
            if self.frame_counters["_mouth_miss"] > self.FRAME_TOLERANCE:
                self.frame_counters["mouth"] = 0
            self.frame_counters["face_loss"] = self.frame_counters.get("face_loss", 0) + 1

        self.frame_counters["_hand_mouth"] = (
            self.frame_counters.get("_hand_mouth", 0) + 1 if analysis.hand_near_mouth else 0
        )
        self.frame_counters["_hand_eyes"] = (
            self.frame_counters.get("_hand_eyes", 0) + 1 if analysis.hand_near_eyes else 0
        )

        for label in analysis.detected_labels:
            self.frame_counters[label] = self.frame_counters.get(label, 0) + 1
            self.frame_counters[f"_miss_{label}"] = 0

        active = set(analysis.detected_labels)
        internal_keys = {"eye", "mouth", "face_loss", "_hand_mouth", "_eye_miss", "_mouth_miss"}

        for label in list(self.frame_counters):
            if label.startswith("_miss_") or label in internal_keys:
                continue
            if label not in active:
                miss_key = f"_miss_{label}"
                self.frame_counters[miss_key] = self.frame_counters.get(miss_key, 0) + 1
                if self.frame_counters[miss_key] > self.FRAME_TOLERANCE:
                    self.frame_counters[label] = 0

    def _check_face_lost(self) -> bool:
        return self.frame_counters.get("face_loss", 0) >= Config.FACE_GONE_STREAK_LIMIT

    def _analyze_frame(self, frame) -> FrameAnalysis:
        analysis = FrameAnalysis()
        frame_h, frame_w = frame.shape[:2]

        analysis.detected_labels, analysis.bbox_list = self.object_detector.detect(frame)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        landmarks = self.face_detector.detect(rgb_frame)

        mouth_position = None
        left_eye_position = None
        right_eye_position = None
        face_width_ratio = 0.25

        if landmarks:
            analysis.has_face = True
            analysis.eye_ratio = (
                self.face_detector.calculate_eye_aspect_ratio(landmarks, Config.LEFT_EYE_INDICES)
                + self.face_detector.calculate_eye_aspect_ratio(landmarks, Config.RIGHT_EYE_INDICES)
            ) / 2.0
            analysis.mouth_ratio = self.face_detector.calculate_mouth_aspect_ratio(landmarks)
            analysis.eyes_closed = analysis.eye_ratio < Config.EAR_THRESHOLD
            analysis.mouth_open = analysis.mouth_ratio > Config.MAR_THRESHOLD

            mx = (landmarks[Config.MOUTH_LEFT_INDEX].x + landmarks[Config.MOUTH_RIGHT_INDEX].x) / 2.0
            my = (landmarks[Config.MOUTH_TOP_INDEX].y + landmarks[Config.MOUTH_BOTTOM_INDEX].y) / 2.0
            mouth_position = (mx, my)
            analysis.mouth_center = (int(mx * frame_w), int(my * frame_h))
            face_width_ratio = abs(landmarks[Config.MOUTH_RIGHT_INDEX].x - landmarks[Config.MOUTH_LEFT_INDEX].x) * 2.0

            left_eye_position = (
                (landmarks[Config.LEFT_EYE_INDICES[0]].x + landmarks[Config.LEFT_EYE_INDICES[3]].x) / 2.0,
                (landmarks[Config.LEFT_EYE_INDICES[0]].y + landmarks[Config.LEFT_EYE_INDICES[3]].y) / 2.0,
            )
            right_eye_position = (
                (landmarks[Config.RIGHT_EYE_INDICES[0]].x + landmarks[Config.RIGHT_EYE_INDICES[3]].x) / 2.0,
                (landmarks[Config.RIGHT_EYE_INDICES[0]].y + landmarks[Config.RIGHT_EYE_INDICES[3]].y) / 2.0,
            )

            if Config.YAWN_INDICATORS.intersection(analysis.detected_labels):
                analysis.mouth_open = False

        analysis.hand_near_mouth, analysis.hand_near_eyes = self.hand_detector.detect(
            rgb_frame, mouth_position, left_eye_position, right_eye_position, face_width_ratio
        )
        return analysis

    def run(self):
        self._initialize_camera()

        while True:
            success, frame = self.camera.read()
            if not success:
                break

            analysis = self._analyze_frame(frame)
            self._update_counters(analysis)
            rendered_frame = self.frame_renderer.render(
                frame, analysis, self.frame_counters, self._check_face_lost()
            )

            cv2.imshow("Hệ Thống Giám Sát Lái Xe", rendered_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        CameraMonitor().run()
    except Exception:
        traceback.print_exc()
