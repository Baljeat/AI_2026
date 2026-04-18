import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import List, Tuple
from config import Config, FrameAnalysis


class VideoFrameRenderer:
    def __init__(self):
        font_paths = ("C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/arial.ttf", "arial.ttf")
        self.body_font = None
        self.header_font = None

        for font_path in font_paths:
            try:
                self.body_font = ImageFont.truetype(font_path, 22)
                self.header_font = ImageFont.truetype(font_path, 18)
                break
            except Exception:
                pass

        if self.body_font is None:
            self.body_font = self.header_font = ImageFont.load_default()

        self.COLOR_PASS = (0, 220, 0)
        self.COLOR_INFO = (0, 220, 255)
        self.COLOR_ALERT = (255, 50, 50)

    def _render_panel(self, draw, x, y, width, title, lines):
        row_height = 28
        panel_height = 38 + len(lines) * row_height + 6

        draw.rectangle(
            [x, y, x + width, y + panel_height],
            fill=(10, 31, 10),
            outline=(30, 74, 30)
        )

        draw.text((x + 8, y + 8), title, font=self.header_font, fill=(129, 199, 132))
        draw.line([(x, y + 32), (x + width, y + 32)], fill=(30, 74, 30))

        for index, (text, color) in enumerate(lines):
            y_offset = y + 38 + index * row_height
            draw.text((x + 8, y_offset), text, font=self.body_font, fill=color)

    def _format_progress_bar(self, current, threshold) -> Tuple[str, Tuple[int, int, int]]:
        filled = min(current, threshold)
        bar = "█" * filled + "░" * (threshold - filled)
        color = self.COLOR_ALERT if current >= threshold else self.COLOR_INFO
        return f"[{bar} {current}/{threshold}]", color

    def render(self, frame, analysis: FrameAnalysis, counters: dict, face_lost: bool):
        frame_height, frame_width = frame.shape[:2]

        if Config.ENABLE_DEBUG:
            for bbox, label, confidence in analysis.bbox_list:
                x1, y1, x2, y2 = map(int, bbox)
                color = (0, 255, 0) if label in ("awake", "TinhTao") else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
                )

        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image)

        MARGIN, PANEL_WIDTH, PANEL_Y = 8, 380, 8

        status_lines = []

        if analysis.has_face:
            status_lines.append(("  Mặt: CÓ", self.COLOR_PASS))
        else:
            progress, color = self._format_progress_bar(
                counters.get("face_loss", 0), Config.FACE_GONE_STREAK_LIMIT
            )
            status_lines.append((f"  Mặt: MẤT! {progress}", color))

        if analysis.eye_ratio is not None:
            progress, color = self._format_progress_bar(
                counters.get("eye", 0), Config.EYE_STREAK_LIMIT
            )
            if analysis.eye_ratio < Config.EAR_THRESHOLD:
                status_lines.append((f"  EAR: {analysis.eye_ratio:.3f} < {Config.EAR_THRESHOLD} -> nhắm {progress}", color))
            else:
                status_lines.append((f"  EAR: {analysis.eye_ratio:.3f} >= {Config.EAR_THRESHOLD} -> mở", self.COLOR_PASS))

        if analysis.mouth_ratio is not None:
            progress, color = self._format_progress_bar(
                counters.get("mouth", 0), Config.MOUTH_STREAK_LIMIT
            )
            if analysis.mouth_ratio > Config.MAR_THRESHOLD:
                status_lines.append((f"  MAR: {analysis.mouth_ratio:.3f} > {Config.MAR_THRESHOLD} -> mở {progress}", color))
            else:
                status_lines.append((f"  MAR: {analysis.mouth_ratio:.3f} <= {Config.MAR_THRESHOLD} -> bình thường", self.COLOR_PASS))

        progress, color = self._format_progress_bar(
            counters.get("_hand_mouth", 0), Config.HAND_MOUTH_STREAK_LIMIT
        )
        status_lines.append((f"  Tay gần miệng: {'CÓ' if analysis.hand_near_mouth else 'KHÔNG'} {progress}", color))

        progress, color = self._format_progress_bar(
            counters.get("_hand_eyes", 0), Config.HAND_EYE_STREAK_LIMIT
        )
        status_lines.append((f"  Tay gần mắt: {'CÓ' if analysis.hand_near_eyes else 'Không'} {progress}", color))

        self._render_panel(draw, MARGIN, PANEL_Y, PANEL_WIDTH, "TRẠNG THÁI", status_lines)

        alert_lines = []

        eye_count = counters.get("eye", 0)
        drowsy_count = counters.get("drowsy", 0)
        progress, color = self._format_progress_bar(
            max(eye_count, int(drowsy_count * Config.EYE_STREAK_LIMIT / Config.YOLO_STREAK_LIMIT)),
            Config.EYE_STREAK_LIMIT
        )
        alert_lines.append((f"  Buồn ngủ (EAR/YOLO) {progress}", color))

        mouth_count = counters.get("mouth", 0)
        yawn_count = counters.get("yawn", 0)
        progress, color = self._format_progress_bar(
            max(mouth_count, int(yawn_count * Config.MOUTH_STREAK_LIMIT / Config.YOLO_STREAK_LIMIT)),
            Config.MOUTH_STREAK_LIMIT
        )
        alert_lines.append((f"  Ngáp (MAR/YOLO) {progress}", color))

        hand_mouth = counters.get("_hand_mouth", 0)
        covered_mouth_count = max(counters.get(k, 0) for k in ("NgapCheMieng", "CheMieng", "yawn_covered"))
        progress, color = self._format_progress_bar(
            max(hand_mouth, int(covered_mouth_count * Config.HAND_MOUTH_STREAK_LIMIT / Config.YOLO_STREAK_LIMIT)),
            Config.HAND_MOUTH_STREAK_LIMIT
        )
        alert_lines.append((f"  Miệng bị che {progress}", color))

        hand_eyes = counters.get("_hand_eyes", 0)
        progress, color = self._format_progress_bar(hand_eyes, Config.HAND_EYE_STREAK_LIMIT)
        alert_lines.append((f"  Mắt bị che {progress}", color))

        face_loss = counters.get("face_loss", 0)
        head_drop_count = max(counters.get(k, 0) for k in ("head drop", "CuiDau"))
        progress, color = self._format_progress_bar(
            max(face_loss, int(head_drop_count * Config.FACE_GONE_STREAK_LIMIT / Config.YOLO_STREAK_LIMIT)),
            Config.FACE_GONE_STREAK_LIMIT
        )
        alert_lines.append((f"  Gục đầu/lạc mặt {progress}", color))

        shown_messages = set()
        for label, message in Config.LABEL_TO_MESSAGE.items():
            if label in Config.SKIP_DETECTION_LABELS:
                continue
            progress, color = self._format_progress_bar(counters.get(label, 0), Config.YOLO_STREAK_LIMIT)
            if message not in shown_messages:
                alert_lines.append((f"  {message:<25}{progress}", color))
                shown_messages.add(message)

        self._render_panel(
            draw, frame_width - PANEL_WIDTH - MARGIN, PANEL_Y, PANEL_WIDTH, "CẢNH BÁO", alert_lines
        )

        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
