import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import threading
import time
import winsound
from PIL import Image, ImageTk, ImageDraw, ImageFont
import traceback
from typing import Dict, Optional

# Các module nhận diện của bạn
from config import Config, FrameAnalysis
from detector import FaceLandmarkDetector, HandGestureDetector, ObjectDetector

# Tông màu tối giản
BG      = "#111827"
CARD    = "#1F2937"
GREEN   = "#10B981"
RED     = "#EF4444"
ACCENT  = "#3B82F6"
WHITE   = "#FFFFFF"
DIM     = "#9CA3AF"
FONT    = "Segoe UI"

THRESH = {
    "drowsy":      Config.EYE_STREAK_LIMIT,
    "yawn":        Config.MOUTH_STREAK_LIMIT,
    "hand_cover":  Config.HAND_MOUTH_STREAK_LIMIT,
    "hand_eyes":   Config.HAND_EYE_STREAK_LIMIT,
    "head_drop":   Config.FACE_GONE_STREAK_LIMIT,
    "phone":       Config.YOLO_STREAK_LIMIT,
    "smoking":     Config.YOLO_STREAK_LIMIT,
}

LABELS = {
    "drowsy": "BUỒN NGỦ", "yawn": "NGÁP MIỆNG",
    "hand_cover": "TAY CHE MIỆNG", "hand_eyes": "TAY CHE MẮT",
    "head_drop": "GỤC ĐẦU", "phone": "ĐIỆN THOẠI", "smoking": "HÚT THUỐC",
}

class MinimalControlPanel:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Điều Khiển Giám Sát Lái Xe")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        self.running = False
        self._last_beep: float = 0.0
        self._streak: int = 0
        self._live: list = []

        self._cam_win: Optional[tk.Toplevel] = None
        self._cam_lbl: Optional[tk.Label] = None

        self.face: Optional[FaceLandmarkDetector] = None
        self.hand: Optional[HandGestureDetector] = None
        self.obj: Optional[ObjectDetector] = None

        # Load Font
        self.overlay_font = None
        for fp in ("C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/arial.ttf"):
            try:
                self.overlay_font = ImageFont.truetype(fp, 16)
                break
            except Exception:
                pass
        if self.overlay_font is None:
            self.overlay_font = ImageFont.load_default()

        self._build()
        self._ready = False
        threading.Thread(target=self._load_models, daemon=True).start()

    def _build(self):
        # Header
        tk.Label(self.root, text="HỆ THỐNG GIÁM SÁT", bg=BG, fg=WHITE, font=(FONT, 18, "bold")).pack(pady=(25, 5))
        
        # Status
        self._status_lbl = tk.Label(self.root, text="STANDBY", bg=BG, fg=DIM, font=(FONT, 12, "bold"))
        self._status_lbl.pack(pady=(0, 20))

        # Controls
        card = tk.Frame(self.root, bg=CARD, padx=20, pady=20)
        card.pack(fill=tk.BOTH, expand=True, padx=30, pady=(0, 25))

        self._btn_cam = tk.Button(
            card, text="▶ BẮT ĐẦU CAMERA",
            command=self.begin,
            bg=ACCENT, fg=WHITE, font=(FONT, 12, "bold"),
            relief=tk.FLAT, pady=10, cursor="hand2",
            activebackground="#2563EB", activeforeground=WHITE,
            state=tk.DISABLED
        )
        self._btn_cam.pack(fill=tk.X, pady=(0, 10))

        self._btn_stop = tk.Button(
            card, text="⏹ DỪNG LẠI",
            command=self.halt,
            bg=RED, fg=WHITE, font=(FONT, 12, "bold"),
            relief=tk.FLAT, pady=10, cursor="hand2",
            activebackground="#DC2626", activeforeground=WHITE,
            state=tk.DISABLED,
        )
        self._btn_stop.pack(fill=tk.X, pady=(0, 10))

        self._btn_quit = tk.Button(
            card, text="❌ THOÁT CHƯƠNG TRÌNH",
            command=self.handle_exit,
            bg="#374151", fg=WHITE, font=(FONT, 12, "bold"),
            relief=tk.FLAT, pady=10, cursor="hand2",
            activebackground="#4B5563", activeforeground=WHITE,
        )
        self._btn_quit.pack(fill=tk.X)

    def _load_models(self):
        try:
            self.root.after(0, lambda: self._btn_cam.config(text="⏳ ĐANG TẢI MODEL..."))
            self.face = FaceLandmarkDetector()
            self.hand = HandGestureDetector()
            self.obj  = ObjectDetector()
            self._ready = True
            self.root.after(0, lambda: self._btn_cam.config(text="▶ BẮT ĐẦU CAMERA", state=tk.NORMAL))
        except Exception:
            traceback.print_exc()

    def _launch_cam(self):
        self._cam_win = tk.Toplevel(self.root)
        self._cam_win.title("Camera Giám Sát")
        self._cam_win.configure(bg="black")
        self._cam_win.protocol("WM_DELETE_WINDOW", self.halt)
        self._cam_lbl = tk.Label(self._cam_win, bg="black")
        self._cam_lbl.pack(fill=tk.BOTH, expand=True)
        self._cam_win.state("zoomed")

    def _destroy_cam(self):
        if self._cam_win and self._cam_win.winfo_exists():
            self._cam_win.destroy()
        self._cam_win = None
        self._cam_lbl = None

    def _stamp(self, frame: np.ndarray, result: FrameAnalysis) -> np.ndarray:
        rows = []
        rows.append(("MẶT: Xác định" if result.has_face else "Mặt: Không xác định được",
                     (74, 222, 128) if result.has_face else (248, 113, 113)))
        if result.eye_ratio is not None:
            c = (248, 113, 113) if result.eyes_closed else (74, 222, 128)
            st = "Nhắm mắt" if result.eyes_closed else "Mở mắt"
            rows.append((f"MẮT: {result.eye_ratio:.3f}  [{st}]", c))
        if result.mouth_ratio is not None:
            c = (252, 211, 77) if result.mouth_open else (74, 222, 128)
            st = "Mở miệng" if result.mouth_open else "Bình thường"
            rows.append((f"MIỆNG: {result.mouth_ratio:.3f}  [{st}]", c))
        if self._live:
            rows.append((">> " + " | ".join(self._live), (248, 113, 113)))
        else:
            rows.append((">> Bình thường", (74, 222, 128)))

        pad, lh, bw = 10, 24, 380
        bh = pad * 2 + len(rows) * lh
        x1, y1 = 12, 12
        hf, wf = frame.shape[:2]
        x2c = min(x1 + bw, wf)
        y2c = min(y1 + bh, hf)
        roi = frame[y1:y2c, x1:x2c].astype(np.float32)
        frame[y1:y2c, x1:x2c] = (roi * 0.2 + np.array([13, 17, 26], dtype=np.float32) * 0.8).clip(0, 255).astype(np.uint8)

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for i, (text, color) in enumerate(rows):
            draw.text((x1 + pad, y1 + pad + i * lh), text, font=self.overlay_font, fill=color)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _beep(self):
        try: winsound.Beep(2000, 800)
        except Exception: pass

    def _loud_beep(self):
        try: winsound.Beep(3200, 4000)
        except Exception: pass

    def _refresh(self, counts: Dict):
        if not self.running: return

        def _pick(*keys): return max(counts.get(k, 0) for k in keys)
        def _scale(v, fr, to): return int(v * to / fr) if fr else 0

        vals = {
            "drowsy":     max(counts.get("eye", 0), _scale(_pick("drowsy", "BuonNgu"), Config.YOLO_STREAK_LIMIT, Config.EYE_STREAK_LIMIT)),
            "yawn":       max(counts.get("mouth", 0), _scale(_pick("yawn", "Ngap"), Config.YOLO_STREAK_LIMIT, Config.MOUTH_STREAK_LIMIT)),
            "hand_cover": max(counts.get("_hand_mouth", 0), _scale(_pick("NgapCheMieng", "CheMieng", "yawn_covered"), Config.YOLO_STREAK_LIMIT, Config.HAND_MOUTH_STREAK_LIMIT)),
            "hand_eyes":  counts.get("_hand_eyes", 0),
            "head_drop":  max(counts.get("face_loss", 0), _scale(_pick("head drop", "CuiDau"), Config.YOLO_STREAK_LIMIT, Config.FACE_GONE_STREAK_LIMIT)),
            "phone":      _pick("phone", "DienThoai", "NgheDienThoai"),
            "smoking":    _pick("smoking", "HutThuoc", "ThuocLa"),
        }

        active = []
        for key, mx in THRESH.items():
            if mx and vals.get(key, 0) >= mx:
                active.append(LABELS[key])

        self._live = active

        if active:
            now = time.time()
            if now - self._last_beep >= 3.0:
                self._last_beep = now
                self._streak += 1
                if self._streak >= 5:
                    threading.Thread(target=self._loud_beep, daemon=True).start()
                else:
                    threading.Thread(target=self._beep, daemon=True).start()
        else:
            self._streak = 0

        # Cập nhật Status
        if active:
            self._status_lbl.config(text=f"⚠️ CẢNH BÁO: {', '.join(active)}", fg=RED)
        else:
            self._status_lbl.config(text="ĐANG HOẠT ĐỘNG AN TOÀN", fg=GREEN)

    def _render(self, frame: np.ndarray, result: FrameAnalysis):
        if not self.running or self._cam_lbl is None: return
        if self._cam_win is None or not self._cam_win.winfo_exists(): return

        lw, lh = self._cam_lbl.winfo_width(), self._cam_lbl.winfo_height()
        h, w = frame.shape[:2]
        if lw > 1 and lh > 1:
            s = min(lw / w, lh / h)
            nw, nh = int(w * s), int(h * s)
        else:
            nw, nh = w, h

        small = cv2.resize(frame, (nw, nh))
        ann = self._stamp(small, result)
        rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        self._cam_lbl.config(image=photo)
        self._cam_lbl._photo = photo

    def _run(self, frame) -> FrameAnalysis:
        res = FrameAnalysis()
        h, w = frame.shape[:2]
        res.detected_labels, res.bbox_list = self.obj.detect(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        lm = self.face.detect(rgb)
        mp, le, re, fw = None, None, None, 0.25
        if lm:
            res.has_face = True
            res.eye_ratio = (self.face.calculate_eye_aspect_ratio(lm, Config.LEFT_EYE_INDICES) + self.face.calculate_eye_aspect_ratio(lm, Config.RIGHT_EYE_INDICES)) / 2.0
            res.mouth_ratio = self.face.calculate_mouth_aspect_ratio(lm)
            res.eyes_closed = res.eye_ratio < Config.EAR_THRESHOLD
            res.mouth_open  = res.mouth_ratio > Config.MAR_THRESHOLD
            mx = (lm[Config.MOUTH_LEFT_INDEX].x + lm[Config.MOUTH_RIGHT_INDEX].x) / 2.0
            my = (lm[Config.MOUTH_TOP_INDEX].y  + lm[Config.MOUTH_BOTTOM_INDEX].y)  / 2.0
            mp = (mx, my)
            res.mouth_center = (int(mx * w), int(my * h))
            fw = abs(lm[Config.MOUTH_RIGHT_INDEX].x - lm[Config.MOUTH_LEFT_INDEX].x) * 2.0
            le = ((lm[Config.LEFT_EYE_INDICES[0]].x + lm[Config.LEFT_EYE_INDICES[3]].x) / 2.0, (lm[Config.LEFT_EYE_INDICES[0]].y + lm[Config.LEFT_EYE_INDICES[3]].y) / 2.0)
            re = ((lm[Config.RIGHT_EYE_INDICES[0]].x + lm[Config.RIGHT_EYE_INDICES[3]].x) / 2.0, (lm[Config.RIGHT_EYE_INDICES[0]].y + lm[Config.RIGHT_EYE_INDICES[3]].y) / 2.0)
            if Config.YAWN_INDICATORS.intersection(res.detected_labels):
                res.mouth_open = False
        hm, he = self.hand.detect(rgb, mp, le, re, fw)
        res.hand_near_mouth = hm
        res.hand_near_eyes  = he
        return res

    _TOL = 4
    def _bump(self, result: FrameAnalysis, counts: Dict):
        if result.has_face:
            counts["eye"]         = counts.get("eye",   0) + 1 if result.eyes_closed else 0
            counts["mouth"]       = counts.get("mouth", 0) + 1 if result.mouth_open  else 0
            counts["face_loss"]   = 0
            counts["_eye_miss"]   = 0
            counts["_mouth_miss"] = 0
        else:
            counts["_eye_miss"]   = counts.get("_eye_miss",   0) + 1
            counts["_mouth_miss"] = counts.get("_mouth_miss", 0) + 1
            if counts["_eye_miss"]   > self._TOL: counts["eye"]   = 0
            if counts["_mouth_miss"] > self._TOL: counts["mouth"] = 0
            counts["face_loss"] = counts.get("face_loss", 0) + 1

        counts["_hand_mouth"] = counts.get("_hand_mouth", 0) + 1 if result.hand_near_mouth else 0
        counts["_hand_eyes"]  = counts.get("_hand_eyes",  0) + 1 if result.hand_near_eyes  else 0

        for label in result.detected_labels:
            counts[label] = counts.get(label, 0) + 1
            counts[f"_m_{label}"] = 0

        active = set(result.detected_labels)
        intern = {"eye", "mouth", "face_loss", "_hand_mouth", "_eye_miss", "_mouth_miss"}
        for label in list(counts):
            if label.startswith("_m_") or label in intern: continue
            if label not in active:
                mk = f"_m_{label}"
                counts[mk] = counts.get(mk, 0) + 1
                if counts[mk] > self._TOL: counts[label] = 0

    def _loop(self):
        try:
            while not self._ready: time.sleep(0.1)

            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                self.root.after(0, lambda: (messagebox.showerror("Lỗi", "Không mở được camera!"), self.halt()))
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  Config.CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_HEIGHT)

            counts: Dict[str, int] = {}
            while self.running:
                ok, frame = cap.read()
                if not ok: break

                result = self._run(frame)
                self._bump(result, counts)

                if Config.ENABLE_DEBUG:
                    for bbox, lbl, conf in result.bbox_list:
                        x1, y1, x2, y2 = map(int, bbox)
                        c = (0, 255, 0) if lbl in ("awake", "TinhTao") else (0, 0, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
                        cv2.putText(frame, f"{lbl} {conf:.2f}", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)

                sc, sr, sf = dict(counts), result, frame.copy()
                self.root.after(0, lambda c=sc: self._refresh(c))
                self.root.after(0, lambda fr=sf, r=sr: self._render(fr, r))
        except Exception:
            traceback.print_exc()
        finally:
            cap.release()

    def begin(self):
        if self.running: return
        self.running = True
        self._status_lbl.config(text="ĐANG HOẠT ĐỘNG", fg=GREEN)
        self._btn_cam.config(state=tk.DISABLED)
        self._btn_stop.config(state=tk.NORMAL)

        self._launch_cam()
        threading.Thread(target=self._loop, daemon=True).start()

    def halt(self):
        self.running = False
        self._streak = 0
        self._status_lbl.config(text="STANDBY", fg=DIM)
        self._btn_cam.config(state=tk.NORMAL)
        self._btn_stop.config(state=tk.DISABLED)
        self._destroy_cam()

    def handle_exit(self):
        self.running = False
        self._destroy_cam()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = MinimalControlPanel(root)
    root.protocol("WM_DELETE_WINDOW", app.handle_exit)
    
    # Căn giữa màn hình và set kích thước vừa đủ cho 3 nút
    window_width = 380
    window_height = 340
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    x = (sw - window_width) // 2
    y = (sh - window_height) // 2
    root.geometry(f"{window_width}x{window_height}+{x}+{y}")
    
    root.mainloop()

if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()