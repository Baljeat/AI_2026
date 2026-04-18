import tkinter as tk
from tkinter import messagebox
from session_recorder import SessionLogger

BG      = "#0a1f0a"
PANEL   = "#0d2810"
CARD    = "#122b14"
BORDER  = "#1e4a1e"
TEXT    = "#d4f0d4"
DIM     = "#6aaa6a"
GREEN   = "#4caf50"
LGREEN  = "#81c784"
ACCENT  = "#a5d6a7"
WHITE   = "#ffffff"
FONT    = "Segoe UI"


class SessionArchiveView(tk.Toplevel):

    def __init__(self, parent: tk.Tk, logger: SessionLogger):
        super().__init__(parent)
        self.title("Lịch Sử Chuyến Đi")
        self.configure(bg=BG)
        self.geometry("900x620")
        self.resizable(True, True)
        self.logger = logger
        self._build()
        self._populate()

    def _build(self):
        hdr = tk.Frame(self, bg=PANEL, height=52)
        hdr.pack(fill=tk.X)
        hdr.pack_propagate(False)
        tk.Label(hdr, text="LỊCH SỬ CHUYẾN ĐI",
                 bg=PANEL, fg=LGREEN, font=(FONT, 15, "bold")).pack(side=tk.LEFT, padx=20, pady=14)
        self._count_lbl = tk.Label(hdr, text="", bg=PANEL, fg=ACCENT, font=(FONT, 11))
        self._count_lbl.pack(side=tk.RIGHT, padx=20)

        content = tk.Frame(self, bg=BG)
        content.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 0))

        left_card = tk.Frame(content, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        left_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        tk.Label(left_card, text="  DANH SÁCH PHIÊN",
                 bg=CARD, fg=LGREEN, font=(FONT, 12, "bold"),
                 anchor="w").pack(fill=tk.X, padx=14, pady=(12, 6))

        self._session_canvas = tk.Canvas(left_card, bg=CARD, highlightthickness=0, bd=0)
        self._session_scroll = tk.Scrollbar(left_card, orient=tk.VERTICAL,
                                            command=self._session_canvas.yview)
        self._session_canvas.configure(yscrollcommand=self._session_scroll.set)

        self._session_inner = tk.Frame(self._session_canvas, bg=CARD)
        self._session_canvas.create_window((0, 0), window=self._session_inner, anchor="nw")
        self._session_inner.bind(
            "<Configure>",
            lambda e: self._session_canvas.configure(scrollregion=self._session_canvas.bbox("all"))
        )

        self._session_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0), pady=(0, 8))
        self._session_scroll.pack(side=tk.LEFT, fill=tk.Y, pady=(0, 8), padx=(0, 4))

        def _on_wheel(event):
            self._session_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        self._session_canvas.bind_all("<MouseWheel>", _on_wheel)
        self._session_canvas.bind("<Destroy>", lambda e: self._session_canvas.unbind_all("<MouseWheel>"))

        self._btn_frames: list = []

        right_card = tk.Frame(content, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        right_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self._detail_hdr = tk.Label(right_card, text="  CHI TIẾT PHIÊN",
                                    bg=CARD, fg=ACCENT, font=(FONT, 12, "bold"),
                                    anchor="w")
        self._detail_hdr.pack(fill=tk.X, padx=14, pady=(12, 6))

        self._detail_inner = tk.Frame(right_card, bg=CARD)
        self._detail_inner.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 8))

        btn_bar = tk.Frame(self, bg=PANEL, height=50)
        btn_bar.pack(fill=tk.X, padx=12, pady=(6, 10))
        btn_bar.pack_propagate(False)

        tk.Button(btn_bar, text="Xóa Toàn Bộ Lịch Sử",
                 command=self._do_clear,
                 bg="#2d5c27", fg=WHITE, font=(FONT, 10, "bold"),
                 relief=tk.FLAT, padx=18, pady=6, cursor="hand2",
                 activebackground="#3d7c37", activeforeground=WHITE,
                 ).pack(side=tk.LEFT, padx=4, pady=8)

        tk.Button(btn_bar, text="Làm Mới",
                 command=self._populate,
                 bg="#1a3d14", fg=ACCENT, font=(FONT, 10, "bold"),
                 relief=tk.FLAT, padx=18, pady=6, cursor="hand2",
                 activebackground="#2a5d24", activeforeground=WHITE,
                 ).pack(side=tk.LEFT, padx=4, pady=8)

        self._status_lbl = tk.Label(btn_bar, text="", bg=PANEL, fg=LGREEN, font=(FONT, 10))
        self._status_lbl.pack(side=tk.LEFT, padx=12)

        self._selected_id: int | None = None

    def _populate(self):
        for frame in self._btn_frames:
            frame.destroy()
        self._btn_frames.clear()

        for w in self._detail_inner.winfo_children():
            w.destroy()

        sessions = self.logger.fetch_all_sessions()
        self._count_lbl.config(text=f"{len(sessions)} phiên đã ghi")

        if not sessions:
            self._status_lbl.config(text="Chưa có phiên nào được ghi.", fg=DIM)
            return

        for t in sessions:
            sid = t["id"]
            dur = int(t.get("duration_seconds") or 0)
            m, s_ = divmod(dur, 60)
            dur_str = f"{m}p{s_:02d}s"
            date_str = (t["started_at"] or "")[:16].replace("T", " ")
            alerts = t.get("total_alerts", 0)

            btn = tk.Frame(self._session_inner, bg=CARD, bd=0,
                           highlightbackground=BORDER, highlightthickness=1)
            btn.pack(fill=tk.X, padx=6, pady=3)

            top_row = tk.Frame(btn, bg=CARD)
            top_row.pack(fill=tk.X, padx=8, pady=(8, 2))

            tk.Label(top_row, text=f"Phiên #{sid}",
                     bg=CARD, fg=LGREEN, font=(FONT, 11, "bold"),
                     anchor="w").pack(side=tk.LEFT)

            tk.Label(top_row, text=f"{alerts} cảnh báo",
                     bg=CARD, fg=ACCENT, font=(FONT, 10),
                     anchor="e").pack(side=tk.RIGHT)

            tk.Label(btn, text=date_str,
                     bg=CARD, fg=DIM, font=(FONT, 9),
                     anchor="w").pack(fill=tk.X, padx=8)

            tk.Label(btn, text=f"Thời lượng: {dur_str}",
                     bg=CARD, fg=DIM, font=(FONT, 9),
                     anchor="w").pack(fill=tk.X, padx=8, pady=(0, 8))

            btn.bind("<Button-1>", lambda e, s=sid: self._on_select(s))
            for child in btn.winfo_children():
                child.bind("<Button-1>", lambda e, s=sid: self._on_select(s))
                for subchild in child.winfo_children():
                    subchild.bind("<Button-1>", lambda e, s=sid: self._on_select(s))

            self._btn_frames.append(btn)

        self._status_lbl.config(text=f"Hiển thị {len(sessions)} phiên.", fg=LGREEN)

    def _on_select(self, sid: int):
        self._selected_id = sid

        for w in self._detail_inner.winfo_children():
            w.destroy()

        session = self.logger.fetch_session(sid)
        alerts = self.logger.fetch_session_alerts(sid)

        if not session:
            self._detail_hdr.config(text="  CHI TIẾT PHIÊN")
            return

        date_str = (session["started_at"] or "")[:16].replace("T", " ")
        self._detail_hdr.config(text=f"  CHI TIẾT PHIÊN #{sid}  ({date_str})")

        stats = [
            ("Buồn Ngủ",        session.get("drowsy_count", 0)),
            ("Ngáp Miệng",      session.get("yawn_count", 0)),
            ("Tay Che Miệng",   session.get("hand_cover_count", 0)),
            ("Gục Đầu",        session.get("head_drop_count", 0)),
            ("Điện Thoại",     session.get("phone_count", 0)),
            ("Hút Thuốc",      session.get("smoking_count", 0)),
        ]

        for i, (label, val) in enumerate(stats):
            bg = CARD if i % 2 == 0 else PANEL
            f = tk.Frame(self._detail_inner, bg=bg)
            f.pack(fill=tk.X, pady=0)
            color = "#ff6666" if val > 0 else DIM
            tk.Label(f, text=label, bg=bg, fg=TEXT, font=(FONT, 10),
                     width=20, anchor="w", padx=8).grid(row=0, column=0, sticky="w")
            tk.Label(f, text=str(val), bg=bg, fg=color, font=(FONT, 10, "bold"),
                     anchor="e", padx=8).grid(row=0, column=1, sticky="e")

        sep = tk.Frame(self._detail_inner, bg=BORDER, height=2)
        sep.pack(fill=tk.X, pady=(8, 4))

        total = session.get("total_alerts", 0)
        total_bg = "#1e3a14" if total > 0 else PANEL
        total_f = tk.Frame(self._detail_inner, bg=total_bg)
        total_f.pack(fill=tk.X, pady=2)
        tk.Label(total_f, text="TỔNG CẢNH BÁO", bg=total_bg, fg=ACCENT, font=(FONT, 10, "bold"),
                 width=20, anchor="w", padx=8).grid(row=0, column=0, sticky="w")
        tc = "#ff6666" if total > 0 else LGREEN
        tk.Label(total_f, text=str(total), bg=total_bg, fg=tc, font=(FONT, 10, "bold"),
                 anchor="e", padx=8).grid(row=0, column=1, sticky="e")

        dur = int(session.get("duration_seconds") or 0)
        m, s_ = divmod(dur, 60)
        dur_f = tk.Frame(self._detail_inner, bg=PANEL)
        dur_f.pack(fill=tk.X, pady=2)
        tk.Label(dur_f, text="THỜI LƯỢNG", bg=PANEL, fg=TEXT, font=(FONT, 10),
                 width=20, anchor="w", padx=8).grid(row=0, column=0, sticky="w")
        tk.Label(dur_f, text=f"{m}p{s_:02d}s", bg=PANEL, fg=ACCENT, font=(FONT, 10),
                 anchor="e", padx=8).grid(row=0, column=1, sticky="e")

        sep2 = tk.Frame(self._detail_inner, bg=BORDER, height=2)
        sep2.pack(fill=tk.X, pady=(8, 4))

        tk.Label(self._detail_inner, text="LOG CẢNH BÁO",
                 bg=CARD, fg=LGREEN, font=(FONT, 11, "bold"),
                 anchor="w", pady=(0, 4)).pack(fill=tk.X)

        if not alerts:
            tk.Label(self._detail_inner, text="  Không có cảnh báo nào",
                     bg=CARD, fg=DIM, font=(FONT, 9), anchor="w").pack(fill=tk.X)
        else:
            for a in alerts:
                ts = (a["timestamp"] or "")[:19].replace("T", " ")
                atype = a.get("alert_type", "")
                sev = a.get("severity", "")
                color = "#ff9999" if sev == "HIGH" else "#ffcc66"
                tk.Label(self._detail_inner,
                         text=f"  [{ts}]  {atype}  ({sev})",
                         bg=CARD, fg=color, font=(FONT, 9), anchor="w").pack(fill=tk.X, pady=1)

    def _do_clear(self):
        ok = messagebox.askyesno(
            "Xác nhận xóa",
            "Xóa TOÀN BỘ lịch sử?\nHành động này không thể hoàn tác.",
            icon="warning", parent=self,
        )
        if not ok:
            return
        self.logger.clear_all_data()
        for w in self._detail_inner.winfo_children():
            w.destroy()
        self._detail_hdr.config(text="  CHI TIẾT PHIÊN")
        for frame in self._btn_frames:
            frame.destroy()
        self._btn_frames.clear()
        self._count_lbl.config(text="0 phiên đã ghi")
        self._status_lbl.config(text="Đã xóa toàn bộ.", fg=LGREEN)
