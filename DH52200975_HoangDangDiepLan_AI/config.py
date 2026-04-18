from dataclasses import dataclass, field
from typing import List, Optional, Tuple

FRAME_RATE = 30

class Config:
    LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
    MOUTH_TOP_INDEX, MOUTH_BOTTOM_INDEX = 13, 14
    MOUTH_LEFT_INDEX, MOUTH_RIGHT_INDEX = 61, 291

    EAR_THRESHOLD = 0.21
    MAR_THRESHOLD = 0.50

    EYE_STREAK_LIMIT = 15
    MOUTH_STREAK_LIMIT = 15
    HAND_MOUTH_STREAK_LIMIT = 15
    HAND_EYE_STREAK_LIMIT = 15
    YOLO_STREAK_LIMIT = 10
    FACE_GONE_STREAK_LIMIT = int(1.0 * FRAME_RATE)

    CAMERA_WIDTH, CAMERA_HEIGHT = 1280, 720
    ENABLE_DEBUG = True

    FACE_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )
    YOLO_WEIGHTS_PATH = "runs/detect/runs/detect/drowsiness_custom2/weights/best.pt"

    MIN_CONFIDENCE_THRESHOLDS = {
        "phone": 0.40, "smoking": 0.55, "yawn": 0.25, "yawn_covered": 0.25,
        "NgapCheMieng": 0.25, "head drop": 0.25, "CuiDau": 0.25,
        "distracted": 0.50, "drowsy": 0.30, "awake": 0.30, "TinhTao": 0.30,
    }

    LABEL_TO_MESSAGE = {
        "phone": "DÙNG ĐIỆN THOẠI",
        "cell phone": "DÙNG ĐIỆN THOẠI",
        "DienThoai": "DÙNG ĐIỆN THOẠI",
        "NgheDienThoai": "NGHE ĐIỆN THOẠI",
        "smoking": "HÚT THUỐC",
        "smoke": "HÚT THUỐC",
        "HutThuoc": "HÚT THUỐC",
        "ThuocLa": "HÚT THUỐC",
        "yawn": "NGÁP",
        "Ngap": "NGÁP",
        "NgapCheMieng": "NGÁP CHE MIỆNG",
        "CheMieng": "NGÁP CHE MIỆNG",
        "yawn_covered": "NGÁP CHE MIỆNG",
        "drowsy": "BUỒN NGỦ",
        "BuonNgu": "BUỒN NGỦ",
        "head drop": "GỤC ĐẦU",
        "CuiDau": "GỤC ĐẦU",
        "distracted": "MẤT TẬP TRUNG",
        "QuayMat": "QUAY MẶT",
        "MatTapTrung": "MẤT TẬP TRUNG",
    }

    YAWN_INDICATORS = frozenset(
        {"yawn", "Ngap", "NgapCheMieng", "CheMieng", "yawn_covered"}
    )

    SKIP_DETECTION_LABELS = frozenset(
        {"drowsy", "BuonNgu", "yawn", "Ngap",
         "NgapCheMieng", "CheMieng", "yawn_covered",
         "head drop", "CuiDau", "QuayMat", "MatTapTrung"}
    )


@dataclass
class FrameAnalysis:
    has_face: bool = False
    eye_ratio: Optional[float] = None
    mouth_ratio: Optional[float] = None
    eyes_closed: bool = False
    mouth_open: bool = False
    hand_near_mouth: bool = False
    hand_near_eyes: bool = False
    detected_labels: List[str] = field(default_factory=list)
    bbox_list: List[Tuple] = field(default_factory=list)
    mouth_center: Optional[Tuple[int, int]] = None
