import json
import os
import sys

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CardWidget,
    CaptionLabel,
    FluentIcon,
    FluentWindow,
    IndeterminateProgressRing,
    InfoBar,
    InfoBarPosition,
    LineEdit,
    NavigationItemPosition,
    PasswordLineEdit,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    ScrollArea,
    StrongBodyLabel,
    SubtitleLabel,
    TableWidget,
    TitleLabel,
    setTheme,
    Theme,
)

import pipeline

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "gui_config.json")


def load_config():
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_config(config):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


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


class HomeInterface(QWidget):
    processRequested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("HomeInterface")
        self.audio_path = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 32, 36, 32)
        layout.setSpacing(16)

        layout.addWidget(TitleLabel("AI 회의록 생성기"))
        layout.addWidget(BodyLabel("회의 녹음 파일을 선택하면 화자분리 → 전사 → 회의록 초안까지 자동으로 처리합니다."))

        card = CardWidget(self)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 20, 24, 20)
        card_layout.setSpacing(12)

        card_layout.addWidget(StrongBodyLabel("1. 녹음 파일 선택"))

        file_row = QHBoxLayout()
        self.path_edit = LineEdit(card)
        self.path_edit.setReadOnly(True)
        self.path_edit.setPlaceholderText("선택된 파일 없음 (.wav, .m4a, .mp3)")
        self.select_btn = PushButton(FluentIcon.FOLDER, "파일 선택", card)
        self.select_btn.clicked.connect(self.select_file)
        file_row.addWidget(self.path_edit, 1)
        file_row.addWidget(self.select_btn)
        card_layout.addLayout(file_row)

        card_layout.addWidget(StrongBodyLabel("2. 처리 시작"))

        action_row = QHBoxLayout()
        self.start_btn = PrimaryPushButton(FluentIcon.PLAY, "처리 시작", card)
        self.start_btn.clicked.connect(self.on_start_clicked)
        self.start_btn.setEnabled(False)
        self.spinner = IndeterminateProgressRing(card)
        self.spinner.setFixedSize(24, 24)
        self.spinner.hide()
        action_row.addWidget(self.start_btn)
        action_row.addWidget(self.spinner)
        action_row.addStretch(1)
        card_layout.addLayout(action_row)

        self.status_label = CaptionLabel("", card)
        card_layout.addWidget(self.status_label)

        layout.addWidget(card)
        layout.addStretch(1)

    def select_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "회의 녹음 파일 선택", "", "오디오 파일 (*.wav *.m4a *.mp3);;모든 파일 (*.*)"
        )
        if path:
            self.audio_path = path
            self.path_edit.setText(path)
            self.start_btn.setEnabled(True)

    def on_start_clicked(self):
        if not self.audio_path:
            return
        self.start_btn.setEnabled(False)
        self.select_btn.setEnabled(False)
        self.spinner.show()
        self.status_label.setText("처리를 시작합니다...")
        self.processRequested.emit(self.audio_path)

    def set_status(self, text):
        self.status_label.setText(text)

    def on_processing_done(self):
        self.start_btn.setEnabled(True)
        self.select_btn.setEnabled(True)
        self.spinner.hide()

    def on_processing_error(self, message):
        self.on_processing_done()
        self.status_label.setText(f"오류 발생: {message}")


class ResultInterface(ScrollArea):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ResultInterface")
        self.setWidgetResizable(True)

        self.result = None
        self.name_edits = {}

        container = QWidget()
        self.setWidget(container)

        layout = QVBoxLayout(container)
        layout.setContentsMargins(36, 32, 36, 32)
        layout.setSpacing(16)

        layout.addWidget(TitleLabel("결과"))

        # 화자 이름 편집 카드
        self.speaker_card = CardWidget(container)
        self.speaker_card_layout = QVBoxLayout(self.speaker_card)
        self.speaker_card_layout.setContentsMargins(24, 20, 24, 20)
        self.speaker_card_layout.setSpacing(10)
        self.speaker_card_layout.addWidget(StrongBodyLabel("화자 이름 (필요하면 실제 이름으로 수정 후 적용)"))
        self.speaker_rows_layout = QVBoxLayout()
        self.speaker_card_layout.addLayout(self.speaker_rows_layout)

        apply_row = QHBoxLayout()
        self.apply_names_btn = PushButton(FluentIcon.SYNC, "이름 적용", self.speaker_card)
        self.apply_names_btn.clicked.connect(self.apply_names)
        apply_row.addWidget(self.apply_names_btn)
        apply_row.addStretch(1)
        self.speaker_card_layout.addLayout(apply_row)
        layout.addWidget(self.speaker_card)

        # 전사 결과 테이블
        transcript_card = CardWidget(container)
        transcript_layout = QVBoxLayout(transcript_card)
        transcript_layout.setContentsMargins(24, 20, 24, 20)
        transcript_layout.addWidget(StrongBodyLabel("화자분리 + 전사 결과"))

        self.table = TableWidget(transcript_card)
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["시작", "종료", "화자", "발화 내용"])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setEditTriggers(TableWidget.NoEditTriggers)
        self.table.setMinimumHeight(320)
        transcript_layout.addWidget(self.table)
        layout.addWidget(transcript_card)

        # 프롬프트 카드
        prompt_card = CardWidget(container)
        prompt_layout = QVBoxLayout(prompt_card)
        prompt_layout.setContentsMargins(24, 20, 24, 20)
        prompt_layout.addWidget(StrongBodyLabel("생성된 프롬프트 (EXAONE / claude.ai 등에 사용)"))
        self.prompt_text = PlainTextEdit(prompt_card)
        self.prompt_text.setReadOnly(True)
        self.prompt_text.setMinimumHeight(160)
        prompt_layout.addWidget(self.prompt_text)

        prompt_btn_row = QHBoxLayout()
        self.copy_prompt_btn = PushButton(FluentIcon.COPY, "프롬프트 복사", prompt_card)
        self.copy_prompt_btn.clicked.connect(self.copy_prompt)
        self.call_api_btn = PrimaryPushButton(FluentIcon.SEND, "EXAONE로 요약 생성", prompt_card)
        self.call_api_btn.clicked.connect(self.call_api)
        prompt_btn_row.addWidget(self.copy_prompt_btn)
        prompt_btn_row.addWidget(self.call_api_btn)
        prompt_btn_row.addStretch(1)
        prompt_layout.addLayout(prompt_btn_row)
        layout.addWidget(prompt_card)

        # 회의록 결과 카드
        minutes_card = CardWidget(container)
        minutes_layout = QVBoxLayout(minutes_card)
        minutes_layout.setContentsMargins(24, 20, 24, 20)
        minutes_layout.addWidget(StrongBodyLabel("회의록 결과"))
        minutes_layout.addWidget(
            CaptionLabel("EXAONE 미연결 상태에서는 claude.ai 등에서 받은 결과를 아래에 직접 붙여넣어 저장할 수 있습니다.")
        )
        self.minutes_text = PlainTextEdit(minutes_card)
        self.minutes_text.setPlaceholderText("여기에 회의록 결과를 붙여넣으세요...")
        self.minutes_text.setMinimumHeight(200)
        minutes_layout.addWidget(self.minutes_text)

        minutes_btn_row = QHBoxLayout()
        self.save_minutes_btn = PushButton(FluentIcon.SAVE, "회의록 저장 (.md)", minutes_card)
        self.save_minutes_btn.clicked.connect(self.save_minutes)
        minutes_btn_row.addWidget(self.save_minutes_btn)
        minutes_btn_row.addStretch(1)
        minutes_layout.addLayout(minutes_btn_row)
        layout.addWidget(minutes_card)

        layout.addStretch(1)

    def load_result(self, result):
        self.result = result

        while self.speaker_rows_layout.count():
            item = self.speaker_rows_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.name_edits = {}

        pitch_by_label = result["pitch_by_label"]
        for label, display in result["display_names"].items():
            pitch = pitch_by_label.get(label)
            pitch_str = f"{pitch:.0f}Hz" if pitch else "추정 실패"
            row = QHBoxLayout()
            row.addWidget(CaptionLabel(f"{display}  (원 레이블: {label}, 평균 피치 {pitch_str})"))
            edit = LineEdit(self.speaker_card)
            edit.setText(display)
            edit.setFixedWidth(200)
            row.addWidget(edit)
            row.addStretch(1)
            self.speaker_rows_layout.addLayout(row)
            self.name_edits[label] = edit

        self.render_table()
        self.prompt_text.setPlainText(result["prompt"])
        self.minutes_text.clear()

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
            original_label = None
            for label, display in self.result["display_names"].items():
                if display == old_display:
                    original_label = label
                    break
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

        InfoBar.success("적용됨", "화자 이름이 반영되었습니다.", parent=self, position=InfoBarPosition.TOP)

    def copy_prompt(self):
        if not self.result:
            return
        QApplication.clipboard().setText(self.result["prompt"])
        InfoBar.success("복사됨", "프롬프트가 클립보드에 복사되었습니다.", parent=self, position=InfoBarPosition.TOP)

    def call_api(self):
        if not self.result:
            return
        if not pipeline.exaone_configured():
            InfoBar.warning(
                "EXAONE 미설정",
                "설정 화면에서 EXAONE API URL/Key를 먼저 입력하세요. 지금은 프롬프트를 복사해서 claude.ai 등에 붙여넣어 사용하세요.",
                parent=self,
                position=InfoBarPosition.TOP,
                duration=5000,
            )
            return
        try:
            minutes = pipeline.call_exaone_api(self.result["prompt"])
            self.minutes_text.setPlainText(minutes)
            InfoBar.success("완료", "EXAONE 응답을 받았습니다.", parent=self, position=InfoBarPosition.TOP)
        except Exception as e:
            InfoBar.error("호출 실패", str(e), parent=self, position=InfoBarPosition.TOP, duration=5000)

    def save_minutes(self):
        text = self.minutes_text.toPlainText().strip()
        if not text:
            InfoBar.warning("내용 없음", "저장할 회의록 내용이 없습니다.", parent=self, position=InfoBarPosition.TOP)
            return
        path, _ = QFileDialog.getSaveFileName(self, "회의록 저장", "회의록.md", "Markdown 파일 (*.md)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            InfoBar.success("저장됨", f"{path}", parent=self, position=InfoBarPosition.TOP)


class SettingsInterface(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("SettingsInterface")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 32, 36, 32)
        layout.setSpacing(16)

        layout.addWidget(TitleLabel("설정"))

        card = CardWidget(self)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(24, 20, 24, 20)
        card_layout.setSpacing(10)

        card_layout.addWidget(StrongBodyLabel("EXAONE API (사내망 VDI 전용)"))
        card_layout.addWidget(CaptionLabel("사내망에서 API 정보를 확보하면 여기에 입력하세요. 비워두면 프롬프트만 생성되고 API 호출은 생략됩니다."))

        card_layout.addWidget(BodyLabel("API URL"))
        self.url_edit = LineEdit(card)
        self.url_edit.setPlaceholderText("https://...")
        card_layout.addWidget(self.url_edit)

        card_layout.addWidget(BodyLabel("API Key"))
        self.key_edit = PasswordLineEdit(card)
        card_layout.addWidget(self.key_edit)

        save_row = QHBoxLayout()
        self.save_btn = PrimaryPushButton(FluentIcon.SAVE, "저장", card)
        self.save_btn.clicked.connect(self.save_settings)
        save_row.addWidget(self.save_btn)
        save_row.addStretch(1)
        card_layout.addLayout(save_row)

        layout.addWidget(card)
        layout.addStretch(1)

        self.load_settings()

    def load_settings(self):
        config = load_config()
        self.url_edit.setText(config.get("exaone_api_url", ""))
        self.key_edit.setText(config.get("exaone_api_key", ""))
        self.apply_env()

    def apply_env(self):
        if self.url_edit.text().strip():
            os.environ["EXAONE_API_URL"] = self.url_edit.text().strip()
        if self.key_edit.text().strip():
            os.environ["EXAONE_API_KEY"] = self.key_edit.text().strip()

    def save_settings(self):
        save_config({
            "exaone_api_url": self.url_edit.text().strip(),
            "exaone_api_key": self.key_edit.text().strip(),
        })
        self.apply_env()
        InfoBar.success("저장됨", "설정이 저장되었습니다.", parent=self, position=InfoBarPosition.TOP)


class MainWindow(FluentWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI 회의록 생성기")
        self.resize(1080, 760)

        self.home_interface = HomeInterface(self)
        self.result_interface = ResultInterface(self)
        self.settings_interface = SettingsInterface(self)

        self.addSubInterface(self.home_interface, FluentIcon.HOME, "홈")
        self.addSubInterface(self.result_interface, FluentIcon.DOCUMENT, "결과")
        self.addSubInterface(
            self.settings_interface, FluentIcon.SETTING, "설정", NavigationItemPosition.BOTTOM
        )

        self.home_interface.processRequested.connect(self.start_processing)

        self.thread = None
        self.worker = None

    def start_processing(self, audio_path):
        self.thread = QThread(self)
        self.worker = ProcessWorker(audio_path)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.home_interface.set_status)
        self.worker.finished.connect(self.on_processing_finished)
        self.worker.error.connect(self.on_processing_error)
        self.worker.finished.connect(self.thread.quit)
        self.worker.error.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)

        self.thread.start()

    def on_processing_finished(self, result):
        self.home_interface.set_status("처리 완료!")
        self.home_interface.on_processing_done()
        self.result_interface.load_result(result)
        self.switchTo(self.result_interface)
        InfoBar.success(
            "처리 완료", "결과 화면으로 이동했습니다.", parent=self, position=InfoBarPosition.TOP
        )

    def on_processing_error(self, message):
        self.home_interface.on_processing_error(message)
        InfoBar.error("처리 실패", message, parent=self, position=InfoBarPosition.TOP, duration=6000)


def main():
    setTheme(Theme.AUTO)
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
