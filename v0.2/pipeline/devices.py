import math
import threading

import numpy as np
import pythoncom
import soundcard
import sounddevice as sd
from scipy.signal import resample as scipy_resample

from .constants import LOOPBACK_BLOCK_FRAMES, LOOPBACK_SAMPLE_RATE


def resample_mono(samples, orig_sr, target_sr):
    if orig_sr == target_sr or len(samples) == 0:
        return samples.astype(np.float32)
    target_len = max(1, int(round(len(samples) * target_sr / orig_sr)))
    return scipy_resample(samples, target_len).astype(np.float32)


def pad_to_length(samples, length):
    if len(samples) < length:
        return np.pad(samples, (0, length - len(samples)))
    return samples


def level_from_rms(rms):
    if rms <= 1e-8:
        return 0.0
    db = 20 * math.log10(max(rms, 1e-8))
    # 설정 테스트·실시간 막대가 작은 목소리에도 움직이도록 -70~-18dB를 사용한다.
    normalized = (db + 70) / 52
    return max(0.0, min(1.0, normalized))


def init_com_for_thread():
    try:
        pythoncom.CoInitialize()
    except Exception:
        pass


def list_audio_devices():
    mics = {}
    default_in = sd.default.device[0]
    hostapis = sd.query_hostapis()
    for info in sd.query_devices():
        if info["max_input_channels"] <= 0:
            continue
        name = info["name"]
        is_wasapi = hostapis[info["hostapi"]]["name"] == "Windows WASAPI"
        existing = mics.get(name)
        # 같은 물리 마이크가 MME/DirectSound/WASAPI로 중복 등록되는 경우가 많다.
        # 출력 장치(find_output_device_index)와 동일하게 WASAPI 항목을 우선한다
        # (지연/안정성이 더 좋고, 루프백 캡처와 API 계열을 맞출 수 있다).
        if existing is None or (is_wasapi and not existing["is_wasapi"]):
            mics[name] = {"index": info["index"], "default": info["index"] == default_in, "is_wasapi": is_wasapi}

    speakers = {}
    try:
        default_speaker_name = soundcard.default_speaker().name
    except Exception:
        default_speaker_name = None
    try:
        for spk in soundcard.all_speakers():
            if spk.name not in speakers:
                speakers[spk.name] = spk.name == default_speaker_name
    except Exception:
        pass

    return {
        "mics": [
            {"name": name, "index": info["index"], "default": info["default"]} for name, info in mics.items()
        ],
        "speakers": [{"name": name, "default": is_default} for name, is_default in speakers.items()],
    }


def find_output_device_index(speaker_name):
    if not speaker_name:
        return None
    candidates = [info for info in sd.query_devices() if info["max_output_channels"] > 0 and info["name"] == speaker_name]
    if not candidates:
        return None
    hostapis = sd.query_hostapis()
    for info in candidates:
        if hostapis[info["hostapi"]]["name"] == "Windows WASAPI":
            return info["index"]
    return candidates[0]["index"]


class DeviceLevelTester:
    def __init__(self, kind, device=None):
        self.kind = kind
        self.device = device
        self.level = 0.0
        self.error = None
        self._stop_event = threading.Event()
        self._stream = None
        self._thread = None

    def start(self):
        if self.kind == "mic":
            self._stream = sd.InputStream(
                samplerate=16000, channels=1, dtype="float32", device=self.device, callback=self._mic_callback
            )
            self._stream.start()
        else:
            self._thread = threading.Thread(target=self._speaker_loop, daemon=True)
            self._thread.start()

    def _mic_callback(self, indata, frames, time_info, status):
        rms = float(np.sqrt(np.mean(np.square(indata)))) if len(indata) else 0.0
        self.level = 0.6 * self.level + 0.4 * rms

    def _speaker_loop(self):
        init_com_for_thread()
        try:
            name = self.device or soundcard.default_speaker().name
            mic = soundcard.get_microphone(name, include_loopback=True)
            with mic.recorder(samplerate=LOOPBACK_SAMPLE_RATE) as rec:
                while not self._stop_event.is_set():
                    data = rec.record(numframes=LOOPBACK_BLOCK_FRAMES)
                    mono = data.mean(axis=1) if data.ndim > 1 and data.shape[1] > 1 else data.flatten()
                    rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) else 0.0
                    self.level = 0.6 * self.level + 0.4 * rms
        except Exception as e:
            self.error = str(e)
        finally:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def get_level(self):
        return {"level": level_from_rms(self.level), "error": self.error}

    def stop(self):
        self._stop_event.set()
        if self._stream:
            self._stream.stop()
            self._stream.close()
        if self._thread:
            self._thread.join(timeout=3)


class RecordPlaybackTester:
    def __init__(self, mic_index=None, speaker_name=None, duration=3):
        self.mic_index = mic_index
        self.speaker_name = speaker_name
        self.duration = duration
        self.status = "recording"
        self.error = None
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            self.status = "recording"
            record_sr = int(sd.query_devices(self.mic_index)["default_samplerate"]) if self.mic_index is not None else 44100
            recording = sd.rec(
                int(self.duration * record_sr),
                samplerate=record_sr,
                channels=1,
                dtype="float32",
                device=self.mic_index,
            )
            sd.wait()

            self.status = "playing"
            speaker_index = find_output_device_index(self.speaker_name) if self.speaker_name else None
            play_sr = int(sd.query_devices(speaker_index)["default_samplerate"]) if speaker_index is not None else record_sr
            audio_to_play = resample_mono(recording.flatten(), record_sr, play_sr) if play_sr != record_sr else recording
            sd.play(audio_to_play, samplerate=play_sr, device=speaker_index)
            sd.wait()

            self.status = "done"
        except Exception as e:
            self.error = str(e)
            self.status = "error"

    def get_status(self):
        return {"status": self.status, "error": self.error}
