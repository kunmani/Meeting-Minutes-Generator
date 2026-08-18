"""실시간용 가벼운 스트리밍 STT (Vosk).

종료 후 medium Whisper / pyannote와 동시에 올리지 않는다.
"""

import json
import os
import threading

import numpy as np

from .constants import VOSK_MODEL_NAME

_vosk_model = None
_vosk_lock = threading.Lock()


def vosk_search_dirs():
    env = (os.environ.get("VOSK_MODEL_PATH") or "").strip()
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    dirs = []
    if env:
        dirs.append(env)
    dirs.append(os.path.join(root, "models", VOSK_MODEL_NAME))
    dirs.append(os.path.join(root, VOSK_MODEL_NAME))
    return dirs


def is_vosk_model_dir(path):
    if not path or not os.path.isdir(path):
        return False
    return os.path.isdir(os.path.join(path, "am")) and os.path.isdir(os.path.join(path, "conf"))


def find_vosk_model_dir():
    for path in vosk_search_dirs():
        if is_vosk_model_dir(path):
            return path
        if os.path.isdir(path):
            try:
                for name in os.listdir(path):
                    nested = os.path.join(path, name)
                    if is_vosk_model_dir(nested):
                        return nested
            except OSError:
                pass
    return None


def parse_vosk_result(payload, speaker_name="화자1"):
    """Vosk JSON을 (start, end, speaker, text) 줄로 바꾼다. 시각은 인식기 시작 기준 초."""
    if not payload:
        return []
    text = (payload.get("text") or "").strip()
    if not text:
        return []
    words = payload.get("result") or []
    if words:
        start = float(words[0].get("start") or 0.0)
        end = float(words[-1].get("end") or start)
    else:
        start = 0.0
        end = 0.0
    return [(start, max(end, start), speaker_name, text)]


def get_vosk_model():
    global _vosk_model
    if _vosk_model is not None:
        return _vosk_model
    with _vosk_lock:
        if _vosk_model is not None:
            return _vosk_model
        model_dir = find_vosk_model_dir()
        if not model_dir:
            return None
        try:
            from vosk import Model, SetLogLevel
        except ImportError:
            return None

        SetLogLevel(-1)
        _vosk_model = Model(model_dir)
        return _vosk_model


def release_vosk_model():
    global _vosk_model
    with _vosk_lock:
        _vosk_model = None
    import gc

    gc.collect()


class LiveStreamTranscriber:
    def __init__(self, sample_rate=16000, speaker_name="화자1"):
        self.sample_rate = int(sample_rate)
        self.speaker_name = speaker_name
        self.partial_text = ""
        self.available = False
        self._rec = None
        model = get_vosk_model()
        if model is None:
            return
        try:
            from vosk import KaldiRecognizer
        except ImportError:
            return

        self._rec = KaldiRecognizer(model, self.sample_rate)
        self._rec.SetWords(True)
        self.available = True

    def feed(self, samples):
        """float32 모노를 넣고 (확정 줄 목록, 부분 문자열)을 반환한다."""
        if not self.available or self._rec is None:
            return [], ""
        audio = np.asarray(samples if samples is not None else [], dtype=np.float32).reshape(-1)
        if len(audio) == 0:
            return [], self.partial_text
        pcm = np.clip(audio, -1.0, 1.0)
        raw = (pcm * 32767.0).astype(np.int16).tobytes()
        finals = []
        try:
            if self._rec.AcceptWaveform(raw):
                payload = json.loads(self._rec.Result() or "{}")
                finals = parse_vosk_result(payload, self.speaker_name)
                self.partial_text = ""
            else:
                payload = json.loads(self._rec.PartialResult() or "{}")
                self.partial_text = (payload.get("partial") or "").strip()
        except Exception:
            return [], self.partial_text
        return finals, self.partial_text

    def finish(self):
        if not self.available or self._rec is None:
            return []
        try:
            payload = json.loads(self._rec.FinalResult() or "{}")
        except Exception:
            payload = {}
        self.partial_text = ""
        self._rec = None
        self.available = False
        return parse_vosk_result(payload, self.speaker_name)
