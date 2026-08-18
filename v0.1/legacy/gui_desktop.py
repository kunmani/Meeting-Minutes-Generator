import sys

import pipeline
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

DARK_QSS = """
* { font-family: "Segoe UI", "Malgun Gothic", sans-serif; }

QWidget#root { background: #0f1117; }

QWidget { color: #e6e8f0; }

QMainWindow { background: #0f1117; }

/* ---------- Sidebar ---------- */
QFrame#sidebar {
    background: #14161f;
    border-right: 1px solid #23263280;
}
QLabel#brand {
    color: #ffffff;
    font-size: 18px;
    font-weight: 700;
    padding: 26px 20px 4px 20px;
}
QLabel#brandSub {
    color: #7d81a0;
    font-size: 11px;
    padding: 0 20px 20px 20px;
}
QPushButton[class="navBtn"] {
    background: transparent;
    border: none;
    border-radius: 10px;
    text-align: left;
    padding: 12px 18px;
    margin: 3px 12px;
    font-size: 14px;
    color: #b7bad0;
}
QPushButton[class="navBtn"]:hover { background: #1d2030; color: #ffffff; }
QPushButton[class="navBtn"]:checked {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6c5ce7, stop:1 #4d8dff);
    color: #ffffff;
    font-weight: 600;
}

/* ---------- Cards ---------- */
QFrame[class="card"] {
    background: #171a24;
    border: 1px solid #262a3a;
    border-radius: 14px;
}
QLabel[class="title"] { font-size: 24px; font-weight: 700; color: #ffffff; }
QLabel[class="subtitle"] { font-size: 13px; color: #9296b3; }
QLabel[class="cardTitle"] { font-size: 15px; font-weight: 700; color: #ffffff; }
QLabel[class="caption"] { font-size: 11px; color: #7d81a0; }

/* ---------- Mode cards ---------- */
QFrame[class="modeCard"] {
    background: #171a24;
    border: 1px solid #262a3a;
    border-radius: 16px;
}
QFrame[class="modeCard"]:hover { border: 1px solid #6c5ce7; }
QFrame[class="modeCardActive"] {
    background: #1c1f34;
    border: 1px solid #7c5cff;
}
QLabel[class="modeEmoji"] { font-size: 30px; }
QLabel[class="modeTitle"] { font-size: 15px; font-weight: 700; color: #ffffff; }
QLabel[class="modeDesc"] { font-size: 11px; color: #9296b3; }

/* ---------- Buttons ---------- */
QPushButton[class="primary"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6c5ce7, stop:1 #4d8dff);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton[class="primary"]:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7d6cf5, stop:1 #5e9dff); }
QPushButton[class="primary"]:disabled { background: #33364a; color: #6b6f89; }

QPushButton[class="secondary"] {
    background: #1e2130;
    color: #d6d8ea;
    border: 1px solid #2c3044;
    border-radius: 10px;
    padding: 10px 20px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton[class="secondary"]:hover { background: #262a3c; }
QPushButton[class="secondary"]:disabled { color: #5a5e78; }

QPushButton[class="danger"] {
    background: #3a1f26;
    color: #ff8a9a;
    border: 1px solid #5c2a35;
    border-radius: 10px;
    padding: 10px 20px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton[class="danger"]:hover { background: #4a252f; }

/* ---------- Inputs ---------- */
QLineEdit, QPlainTextEdit {
    background: #10121a;
    border: 1px solid #262a3a;
    border-radius: 8px;
    padding: 8px 10px;
    color: #e6e8f0;
    font-size: 13px;
    selection-background-color: #6c5ce7;
}
QLineEdit:focus, QPlainTextEdit:focus { border: 1px solid #7c5cff; }

QTableWidget {
    background: #10121a;
    border: 1px solid #262a3a;
    border-radius: 8px;
    gridline-color: #21243244;
    color: #d6d8ea;
}
QHeaderView::section {
    background: #171a24;
    color: #9296b3;
    border: none;
    border-bottom: 1px solid #262a3a;
    padding: 6px;
    font-weight: 600;
}

QProgressBar {
    background: #1e2130;
    border: none;
    border-radius: 6px;
    height: 8px;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #6c5ce7, stop:1 #4d8dff);
    border-radius: 6px;
}

QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; }
QScrollBar::handle:vertical { background: #2c3044; border-radius: 5px; min-height: 30px; }
QScrollBar::handle:vertical:hover { background: #3a3f5a; }

QLabel[class="pulseOn"] { color: #ff5c7a; font-size: 13px; font-weight: 700; }
QLabel[class="pulseOff"] { color: #7d81a0; font-size: 13px; }
"""


def card(title=None):
    frame = QFrame()
    frame.setProperty("class", "card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(22, 18, 22, 18)
    layout.setSpacing(10)
    if title:
        label = QLabel(title)
        label.setProperty("class", "cardTitle")
        layout.addWidget(label)
    return frame, layout


class ProcessWorker(QObject):
    progress = Signal(str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, audio_file):
        super().__init__()
        self.audio_file = audio_file

    def run(self):
        try:
            result = pipeline.process_audio_file(self.audio_file, progress_cb=self.progress.emit)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class StopLiveWorker(QObject):
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, session):
        super().__init__()
        self.session = session

    def run(self):
        try:
            result = self.session.stop()
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class LiveBridge(QObject):
    chunk_processed = Signal(list, list, object)
    error = Signal(str)


class HomeView(QWidget):
    processRequested = Signal(str)
    liveResultReady = Signal(dict)

    def __init__(self):
        super().__init__()
        self.audio_path = None
        self.live_session = None
        self.live_bridge = None
        self.elapsed_seconds = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(40, 36, 40, 36)
        outer.setSpacing(18)

        title = QLabel("AI 회의록 생성기")
        title.setProperty("class", "title")
        subtitle = QLabel("회의 녹음 파일을 올리거나, 지금 바로 녹음을 시작해서 회의록을 만드세요.")
        subtitle.setProperty("class", "subtitle")
        outer.addWidget(title)
        outer.addWidget(subtitle)

        # 모드 선택 카드
        mode_row = QHBoxLayout()
        mode_row.setSpacing(16)
        self.file_mode_card = self._build_mode_card("📁", "파일로 처리", "이미 녹음된 파일을 올려서 처리")
        self.live_mode_card = self._build_mode_card("🎙️", "실시간 녹음", "지금 마이크로 녹음하며 실시간 처리")
        self.file_mode_card.mousePressEvent = lambda e: self._switch_mode(0)
        self.live_mode_card.mousePressEvent = lambda e: self._switch_mode(1)
        mode_row.addWidget(self.file_mode_card)
        mode_row.addWidget(self.live_mode_card)
        outer.addLayout(mode_row)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_file_panel())
        self.stack.addWidget(self._build_live_panel())
        outer.addWidget(self.stack)
        outer.addStretch(1)

        self._switch_mode(0)

    def _build_mode_card(self, emoji, title_text, desc_text):
        frame = QFrame()
        frame.setProperty("class", "modeCard")
        frame.setCursor(Qt.PointingHandCursor)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(4)
        e = QLabel(emoji)
        e.setProperty("class", "modeEmoji")
        t = QLabel(title_text)
        t.setProperty("class", "modeTitle")
        d = QLabel(desc_text)
        d.setProperty("class", "modeDesc")
        layout.addWidget(e)
        layout.addWidget(t)
        layout.addWidget(d)
        return frame

    def _switch_mode(self, index):
        self.stack.setCurrentIndex(index)
        for i, c in enumerate([self.file_mode_card, self.live_mode_card]):
            c.setProperty("class", "modeCardActive" if i == index else "modeCard")
            c.style().unpolish(c)
            c.style().polish(c)

    # ---------------- 파일 모드 ----------------

    def _build_file_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(16)

        frame, body = card("녹음 파일 선택")
        row = QHBoxLayout()
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("선택된 파일 없음 (.wav, .m4a, .mp3)")
        select_btn = QPushButton("파일 선택")
        select_btn.setProperty("class", "secondary")
        select_btn.clicked.connect(self.select_file)
        row.addWidget(self.path_edit, 1)
        row.addWidget(select_btn)
        body.addLayout(row)

        self.start_btn = QPushButton("▶  처리 시작")
        self.start_btn.setProperty("class", "primary")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self._on_start_clicked)
        body.addWidget(self.start_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.hide()
        body.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setProperty("class", "caption")
        body.addWidget(self.status_label)

        layout.addWidget(frame)
        layout.addStretch(1)
        return panel

    def select_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "회의 녹음 파일 선택", "", "오디오 파일 (*.wav *.m4a *.mp3);;모든 파일 (*.*)"
        )
        if path:
            self.audio_path = path
            self.path_edit.setText(path)
            self.start_btn.setEnabled(True)

    def _on_start_clicked(self):
        if not self.audio_path:
            return
        self.start_btn.setEnabled(False)
        self.progress_bar.show()
        self.status_label.setText("처리를 시작합니다...")
        self.processRequested.emit(self.audio_path)

    def set_status(self, text):
        self.status_label.setText(text)

    def on_processing_done(self):
        self.start_btn.setEnabled(True)
        self.progress_bar.hide()

    def on_processing_error(self, message):
        self.on_processing_done()
        self.status_label.setText(f"오류 발생: {message}")

    # ---------------- 실시간 모드 ----------------

    def _build_live_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(16)

        frame, body = card()
        header_row = QHBoxLayout()
        self.rec_indicator = QLabel("● 대기 중")
        self.rec_indicator.setProperty("class", "pulseOff")
        self.timer_label = QLabel("00:00")
        self.timer_label.setProperty("class", "caption")
        header_row.addWidget(self.rec_indicator)
        header_row.addStretch(1)
        header_row.addWidget(self.timer_label)
        body.addLayout(header_row)

        btn_row = QHBoxLayout()
        self.record_btn = QPushButton("🎙  녹음 시작")
        self.record_btn.setProperty("class", "primary")
        self.record_btn.clicked.connect(self._toggle_recording)
        btn_row.addWidget(self.record_btn)
        btn_row.addStretch(1)
        body.addLayout(btn_row)

        note = QLabel(
            "약 15초 단위로 화자분리+전사가 갱신됩니다 (진짜 프레임 단위 실시간은 아님). "
            "요약 자동 갱신은 설정에서 EXAONE API를 연결해야 동작합니다."
        )
        note.setProperty("class", "caption")
        note.setWordWrap(True)
        body.addWidget(note)

        layout.addWidget(frame)

        live_frame, live_body = card("실시간 전사")
        self.live_transcript = QPlainTextEdit()
        self.live_transcript.setReadOnly(True)
        self.live_transcript.setMinimumHeight(180)
        live_body.addWidget(self.live_transcript)
        layout.addWidget(live_frame)

        summary_frame, summary_body = card("실시간 요약 (EXAONE 연결 시 자동 갱신)")
        self.live_summary = QPlainTextEdit()
        self.live_summary.setReadOnly(True)
        self.live_summary.setPlaceholderText("EXAONE API가 설정되어 있지 않아 실시간 요약은 비활성 상태입니다.")
        self.live_summary.setMinimumHeight(140)
        summary_body.addWidget(self.live_summary)
        layout.addWidget(summary_frame)

        layout.addStretch(1)
        return panel

    def _toggle_recording(self):
        if self.live_session is None:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self):
        self.live_transcript.clear()
        self.live_summary.clear()
        self.elapsed_seconds = 0
        self.timer_label.setText("00:00")
        self.rec_indicator.setText("● 녹음 중")
        self.rec_indicator.setProperty("class", "pulseOn")
        self.rec_indicator.style().unpolish(self.rec_indicator)
        self.rec_indicator.style().polish(self.rec_indicator)

        self.live_bridge = LiveBridge()
        self.live_bridge.chunk_processed.connect(self._on_live_chunk)
        self.live_bridge.error.connect(self._on_live_error)

        self.live_session = pipeline.LiveMeetingSession(
            chunk_seconds=15,
            on_chunk_processed=lambda cl, al, s: self.live_bridge.chunk_processed.emit(cl, al, s),
            on_error=lambda msg: self.live_bridge.error.emit(msg),
        )
        self.live_session.start()
        self.timer.start(1000)

        self.record_btn.setText("⏹  녹음 종료 및 처리")
        self.record_btn.setProperty("class", "danger")
        self.record_btn.style().unpolish(self.record_btn)
        self.record_btn.style().polish(self.record_btn)

    def _stop_recording(self):
        self.timer.stop()
        self.record_btn.setEnabled(False)
        self.rec_indicator.setText("● 마지막 구간 처리 중...")

        self.stop_thread = QThread(self)
        self.stop_worker = StopLiveWorker(self.live_session)
        self.stop_worker.moveToThread(self.stop_thread)
        self.stop_thread.started.connect(self.stop_worker.run)
        self.stop_worker.finished.connect(self._on_live_finished)
        self.stop_worker.error.connect(self._on_live_error)
        self.stop_worker.finished.connect(self.stop_thread.quit)
        self.stop_worker.error.connect(self.stop_thread.quit)
        self.stop_thread.finished.connect(self.stop_thread.deleteLater)
        self.stop_thread.start()

    def _on_live_finished(self, result):
        self.live_session = None
        self.record_btn.setEnabled(True)
        self.record_btn.setText("🎙  녹음 시작")
        self.record_btn.setProperty("class", "primary")
        self.record_btn.style().unpolish(self.record_btn)
        self.record_btn.style().polish(self.record_btn)
        self.rec_indicator.setText("● 대기 중")
        self.rec_indicator.setProperty("class", "pulseOff")
        self.rec_indicator.style().unpolish(self.rec_indicator)
        self.rec_indicator.style().polish(self.rec_indicator)

        if result["transcript_lines"]:
            self.liveResultReady.emit(result)

    def _on_live_chunk(self, chunk_lines, all_lines, latest_summary):
        for start, end, speaker, text in chunk_lines:
            self.live_transcript.appendPlainText(f"[{start:6.1f}s] {speaker}: {text}")
        if latest_summary:
            self.live_summary.setPlainText(latest_summary)

    def _on_live_error(self, message):
        self.live_transcript.appendPlainText(f"[오류] {message}")

    def _tick(self):
        self.elapsed_seconds += 1
        m, s = divmod(self.elapsed_seconds, 60)
        self.timer_label.setText(f"{m:02d}:{s:02d}")


class ResultView(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.result = None
        self.name_edits = {}
        self.template_path = None

        container = QWidget()
        self.setWidget(container)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(40, 36, 40, 36)
        layout.setSpacing(16)

        title = QLabel("결과")
        title.setProperty("class", "title")
        layout.addWidget(title)

        self.speaker_frame, self.speaker_body = card("화자 이름 (필요하면 실제 이름으로 수정 후 적용)")
        self.speaker_rows = QVBoxLayout()
        self.speaker_body.addLayout(self.speaker_rows)
        apply_row = QHBoxLayout()
        apply_btn = QPushButton("이름 적용")
        apply_btn.setProperty("class", "secondary")
        apply_btn.clicked.connect(self.apply_names)
        apply_row.addWidget(apply_btn)
        apply_row.addStretch(1)
        self.speaker_body.addLayout(apply_row)
        layout.addWidget(self.speaker_frame)

        transcript_frame, transcript_body = card("화자분리 + 전사 결과")
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["시작", "종료", "화자", "발화 내용"])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setMinimumHeight(300)
        transcript_body.addWidget(self.table)
        layout.addWidget(transcript_frame)

        prompt_frame, prompt_body = card("생성된 프롬프트 (EXAONE / claude.ai 등에 사용)")
        self.prompt_text = QPlainTextEdit()
        self.prompt_text.setReadOnly(True)
        self.prompt_text.setMinimumHeight(150)
        prompt_body.addWidget(self.prompt_text)
        prompt_btn_row = QHBoxLayout()
        copy_btn = QPushButton("프롬프트 복사")
        copy_btn.setProperty("class", "secondary")
        copy_btn.clicked.connect(self.copy_prompt)
        call_btn = QPushButton("EXAONE로 요약 생성")
        call_btn.setProperty("class", "primary")
        call_btn.clicked.connect(self.call_api)
        prompt_btn_row.addWidget(copy_btn)
        prompt_btn_row.addWidget(call_btn)
        prompt_btn_row.addStretch(1)
        prompt_body.addLayout(prompt_btn_row)
        layout.addWidget(prompt_frame)

        minutes_frame, minutes_body = card("회의록 결과")
        hint = QLabel("EXAONE 미연결 상태에서는 claude.ai 등에서 받은 결과를 아래에 직접 붙여넣으세요.")
        hint.setProperty("class", "caption")
        minutes_body.addWidget(hint)
        self.minutes_text = QPlainTextEdit()
        self.minutes_text.setPlaceholderText("여기에 회의록 결과(## 회의 요약 / ## 안건별 정리 / ## 결정사항 / ## 액션아이템)를 붙여넣으세요...")
        self.minutes_text.setMinimumHeight(180)
        minutes_body.addWidget(self.minutes_text)
        layout.addWidget(minutes_frame)

        export_frame, export_body = card("내보내기")
        tpl_row = QHBoxLayout()
        self.template_edit = QLineEdit()
        self.template_edit.setReadOnly(True)
        self.template_edit.setPlaceholderText("서식(템플릿) 파일 없음 — 안 넣으면 기본 포맷으로 생성")
        tpl_btn = QPushButton("PPT 서식 파일 선택")
        tpl_btn.setProperty("class", "secondary")
        tpl_btn.clicked.connect(self.select_template)
        tpl_row.addWidget(self.template_edit, 1)
        tpl_row.addWidget(tpl_btn)
        export_body.addLayout(tpl_row)

        export_btn_row = QHBoxLayout()
        pptx_btn = QPushButton("📊  PPT로 내보내기")
        pptx_btn.setProperty("class", "primary")
        pptx_btn.clicked.connect(self.export_pptx)
        pdf_btn = QPushButton("📄  PDF로 내보내기")
        pdf_btn.setProperty("class", "secondary")
        pdf_btn.clicked.connect(self.export_pdf)
        export_btn_row.addWidget(pptx_btn)
        export_btn_row.addWidget(pdf_btn)
        export_btn_row.addStretch(1)
        export_body.addLayout(export_btn_row)

        self.export_status = QLabel("")
        self.export_status.setProperty("class", "caption")
        export_body.addWidget(self.export_status)

        layout.addWidget(export_frame)
        layout.addStretch(1)

    def load_result(self, result):
        self.result = result

        while self.speaker_rows.count():
            item = self.speaker_rows.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.name_edits = {}

        pitch_by_label = result["pitch_by_label"]
        for label, display in result["display_names"].items():
            pitch = pitch_by_label.get(label)
            pitch_str = f"{pitch:.0f}Hz" if pitch else "추정 실패"
            row = QHBoxLayout()
            cap = QLabel(f"{display}  (원 레이블: {label}, 평균 피치 {pitch_str})")
            cap.setProperty("class", "caption")
            edit = QLineEdit()
            edit.setText(display)
            edit.setFixedWidth(200)
            row.addWidget(cap)
            row.addWidget(edit)
            row.addStretch(1)
            self.speaker_rows.addLayout(row)
            self.name_edits[label] = edit

        self.render_table()
        self.prompt_text.setPlainText(result["prompt"])
        self.minutes_text.clear()
        self.export_status.setText("")

    def render_table(self):
        transcript_lines = self.result["transcript_lines"]
        self.table.setRowCount(len(transcript_lines))
        for row, (start, end, speaker_display, text) in enumerate(transcript_lines):
            self.table.setItem(row, 0, QTableWidgetItem(f"{start:.2f}s"))
            self.table.setItem(row, 1, QTableWidgetItem(f"{end:.2f}s"))
            self.table.setItem(row, 2, QTableWidgetItem(speaker_display))
            self.table.setItem(row, 3, QTableWidgetItem(text))

    def apply_names(self):
        if not self.result:
            return
        renamed = {label: edit.text().strip() or label for label, edit in self.name_edits.items()}

        new_lines = []
        for start, end, old_display, text in self.result["transcript_lines"]:
            original_label = next(
                (l for l, d in self.result["display_names"].items() if d == old_display), None
            )
            new_display = renamed.get(original_label, old_display) if original_label else old_display
            new_lines.append((start, end, new_display, text))

        self.result["transcript_lines"] = new_lines
        self.result["display_names"] = {
            label: renamed.get(label, display) for label, display in self.result["display_names"].items()
        }
        transcript_text = pipeline.format_transcript_text(new_lines)
        self.result["transcript_text"] = transcript_text
        self.result["prompt"] = pipeline.build_prompt(transcript_text)

        self.render_table()
        self.prompt_text.setPlainText(self.result["prompt"])
        self.export_status.setText("화자 이름이 반영되었습니다.")

    def copy_prompt(self):
        if not self.result:
            return
        QApplication.clipboard().setText(self.result["prompt"])
        self.export_status.setText("프롬프트가 클립보드에 복사되었습니다.")

    def call_api(self):
        if not self.result:
            return
        if not pipeline.exaone_configured():
            self.export_status.setText("EXAONE 미설정: 설정 화면에서 API를 연결하거나, 프롬프트를 복사해 claude.ai 등에 붙여넣으세요.")
            return
        try:
            minutes = pipeline.call_exaone_api(self.result["prompt"])
            self.minutes_text.setPlainText(minutes)
            self.export_status.setText("EXAONE 응답을 받았습니다.")
        except Exception as e:
            self.export_status.setText(f"호출 실패: {e}")

    def select_template(self):
        path, _ = QFileDialog.getOpenFileName(self, "PPT 서식 파일 선택", "", "PowerPoint 파일 (*.pptx)")
        if path:
            self.template_path = path
            self.template_edit.setText(path)

    def _current_minutes_text(self):
        text = self.minutes_text.toPlainText().strip()
        if text:
            return text
        return None

    def export_pptx(self):
        minutes = self._current_minutes_text()
        if not minutes:
            self.export_status.setText("회의록 결과가 비어 있습니다. 먼저 결과를 붙여넣거나 EXAONE 호출을 해주세요.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "PPT로 저장", "회의록.pptx", "PowerPoint 파일 (*.pptx)")
        if not path:
            return
        try:
            pipeline.export_to_pptx(minutes, path, template_path=self.template_path)
            self.export_status.setText(f"PPT 저장됨: {path}")
        except Exception as e:
            self.export_status.setText(f"PPT 내보내기 실패: {e}")

    def export_pdf(self):
        minutes = self._current_minutes_text()
        if not minutes:
            self.export_status.setText("회의록 결과가 비어 있습니다. 먼저 결과를 붙여넣거나 EXAONE 호출을 해주세요.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "PDF로 저장", "회의록.pdf", "PDF 파일 (*.pdf)")
        if not path:
            return
        try:
            pipeline.export_to_pdf(minutes, path)
            self.export_status.setText(f"PDF 저장됨: {path}")
        except Exception as e:
            self.export_status.setText(f"PDF 내보내기 실패: {e}")


class SettingsView(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 36, 40, 36)
        layout.setSpacing(16)

        title = QLabel("설정")
        title.setProperty("class", "title")
        layout.addWidget(title)

        frame, body = card("EXAONE API (사내망 VDI 전용)")
        hint = QLabel("사내망에서 API 정보를 확보하면 입력하세요. 비워두면 프롬프트만 생성되고 자동 호출은 생략됩니다.")
        hint.setProperty("class", "caption")
        hint.setWordWrap(True)
        body.addWidget(hint)

        body.addWidget(QLabel("API URL"))
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("https://...")
        body.addWidget(self.url_edit)

        body.addWidget(QLabel("API Key"))
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        body.addWidget(self.key_edit)

        save_row = QHBoxLayout()
        save_btn = QPushButton("저장")
        save_btn.setProperty("class", "primary")
        save_btn.clicked.connect(self.save_settings)
        save_row.addWidget(save_btn)
        save_row.addStretch(1)
        body.addLayout(save_row)

        self.status_label = QLabel("")
        self.status_label.setProperty("class", "caption")
        body.addWidget(self.status_label)

        layout.addWidget(frame)
        layout.addStretch(1)

        self.load_settings()

    def load_settings(self):
        config = pipeline_load_config()
        self.url_edit.setText(config.get("exaone_api_url", ""))
        self.key_edit.setText(config.get("exaone_api_key", ""))
        self._apply_env()

    def _apply_env(self):
        import os

        if self.url_edit.text().strip():
            os.environ["EXAONE_API_URL"] = self.url_edit.text().strip()
        if self.key_edit.text().strip():
            os.environ["EXAONE_API_KEY"] = self.key_edit.text().strip()

    def save_settings(self):
        pipeline_save_config(
            {"exaone_api_url": self.url_edit.text().strip(), "exaone_api_key": self.key_edit.text().strip()}
        )
        self._apply_env()
        self.status_label.setText("설정이 저장되었습니다.")


def pipeline_load_config():
    import json
    import os

    path = os.path.join(os.path.dirname(__file__), "gui_config.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def pipeline_save_config(config):
    import json
    import os

    path = os.path.join(os.path.dirname(__file__), "gui_config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI 회의록 생성기")
        self.resize(1120, 780)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(0)

        brand = QLabel("AI 회의록")
        brand.setObjectName("brand")
        brand_sub = QLabel("MEETING MINUTES")
        brand_sub.setObjectName("brandSub")
        side_layout.addWidget(brand)
        side_layout.addWidget(brand_sub)

        self.nav_buttons = []
        for i, (icon, name) in enumerate([("🏠", "홈"), ("📋", "결과"), ("⚙️", "설정")]):
            btn = QPushButton(f"  {icon}   {name}")
            btn.setProperty("class", "navBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda checked, idx=i: self.switch_page(idx))
            side_layout.addWidget(btn)
            self.nav_buttons.append(btn)
        side_layout.addStretch(1)

        root_layout.addWidget(sidebar)

        self.pages = QStackedWidget()
        self.home_view = HomeView()
        self.result_view = ResultView()
        self.settings_view = SettingsView()
        self.pages.addWidget(self.home_view)
        self.pages.addWidget(self.result_view)
        self.pages.addWidget(self.settings_view)
        root_layout.addWidget(self.pages, 1)

        self.home_view.processRequested.connect(self.start_processing)
        self.home_view.liveResultReady.connect(self.on_live_result_ready)

        self.switch_page(0)

        self.thread = None
        self.worker = None

    def switch_page(self, index):
        self.pages.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            btn.setChecked(i == index)

    def start_processing(self, audio_path):
        self.thread = QThread(self)
        self.worker = ProcessWorker(audio_path)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.home_view.set_status)
        self.worker.finished.connect(self.on_processing_finished)
        self.worker.error.connect(self.on_processing_error)
        self.worker.finished.connect(self.thread.quit)
        self.worker.error.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def on_processing_finished(self, result):
        self.home_view.set_status("처리 완료!")
        self.home_view.on_processing_done()
        self.result_view.load_result(result)
        self.switch_page(1)

    def on_processing_error(self, message):
        self.home_view.on_processing_error(message)

    def on_live_result_ready(self, result):
        self.result_view.load_result(result)
        self.switch_page(1)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
