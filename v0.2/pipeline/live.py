import os
import queue
import tempfile
import threading
import time
from difflib import SequenceMatcher

import numpy as np
import pythoncom
import soundcard
import sounddevice as sd
import soundfile as sf

from .constants import (
    LIVE_CHUNK_SECONDS,
    LIVE_OVERLAP_SECONDS,
    LOOPBACK_BLOCK_FRAMES,
    LOOPBACK_SAMPLE_RATE,
    SPEECH_RMS_MIN,
)
from .devices import init_com_for_thread, level_from_rms, pad_to_length, resample_mono
from .minutes import build_prompt, build_rolling_prompt, format_transcript_text, generate_minutes, llm_configured
from .models import get_whisper_model, release_diarize_models
from .streaming_stt import LiveStreamTranscriber
from .transcribe import process_audio_file, transcribe_live_chunk


def _time_overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _text_similarity(a, b):
    left = (a or "").strip()
    right = (b or "").strip()
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right).ratio()


def merge_dual_stream_lines(mic_lines, loop_lines, overlap_sec=0.25, text_ratio=0.72):
    """마이크 누설로 시스템 사운드와 같은 말이 두 줄로 남는 것을 줄인다.

    시간이 겹치고 문장이 비슷하면 마이크 쪽을 버리고 루프백(시스템 사운드)을 남긴다.
    """
    kept_mic = []
    for mic in mic_lines:
        duplicate = False
        for loop in loop_lines:
            if _time_overlap(mic, loop) >= overlap_sec and _text_similarity(mic[3], loop[3]) >= text_ratio:
                duplicate = True
                break
        if not duplicate:
            kept_mic.append(mic)
    return sorted(kept_mic + list(loop_lines), key=lambda line: line[0])


def _peak_rms(blocks):
    peak = 0.0
    for block in blocks or []:
        if block is None or len(block) == 0:
            continue
        peak = max(peak, float(np.sqrt(np.mean(np.square(block)))))
    return peak


def _audio_rms(samples):
    if samples is None or len(samples) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples))))


def _frame_peak_rms(samples, frame=1600):
    if samples is None or len(samples) == 0:
        return 0.0
    peak = 0.0
    for i in range(0, len(samples), frame):
        peak = max(peak, _audio_rms(samples[i : i + frame]))
    return peak


def mix_live_streams(mic_audio, loop_audio):
    mic = np.asarray(mic_audio if mic_audio is not None else [], dtype=np.float32).reshape(-1)
    loop = np.asarray(loop_audio if loop_audio is not None else [], dtype=np.float32).reshape(-1)
    if len(mic) == 0 and len(loop) == 0:
        return np.zeros(0, dtype=np.float32)
    if len(mic) == 0:
        return loop
    if len(loop) == 0:
        return mic
    length = max(len(mic), len(loop))
    mixed = (pad_to_length(mic, length) + pad_to_length(loop, length)) * 0.5
    return np.clip(mixed.astype(np.float32), -1.0, 1.0)


class LiveMeetingSession:
    def __init__(
        self,
        chunk_seconds=None,
        sample_rate=16000,
        include_system_audio=False,
        mic_device=None,
        speaker_name=None,
        num_speakers=None,
        hint_terms=None,
        on_chunk_processed=None,
        on_error=None,
        capture_mic=True,
    ):
        self.chunk_seconds = LIVE_CHUNK_SECONDS if chunk_seconds is None else chunk_seconds
        self.sample_rate = sample_rate
        self.capture_mic = bool(capture_mic)
        self.capture_speaker = bool(include_system_audio)
        self.include_system_audio = self.capture_speaker
        raw_mic_device = mic_device if mic_device is not None else os.environ.get("MIC_DEVICE") or None
        self.mic_device = int(raw_mic_device) if raw_mic_device is not None and str(raw_mic_device).strip() != "" else None
        self.speaker_name = speaker_name or os.environ.get("SPEAKER_DEVICE") or None
        self.num_speakers = num_speakers
        self.hint_terms = hint_terms
        self.on_chunk_processed = on_chunk_processed
        self.on_error = on_error

        self._audio_queue = queue.Queue()
        self._chunk_queue = queue.Queue(maxsize=8)
        self._mic_stream = None
        self._loopback_thread = None
        self._loopback_stop = threading.Event()
        self._worker_thread = None
        self._process_thread = None
        self._stop_event = threading.Event()

        self._stream_transcriber = None
        self._partial_lock = threading.Lock()
        self._partial_text = ""
        self._all_transcript_lines = []
        self._elapsed_offset = 0.0
        self._latest_minutes = None
        self._summary_lock = threading.Lock()
        self._summary_generating = False
        self._recording_path = None
        self._recording_file = None
        self._recording_lock = threading.Lock()
        self._recording_samples = 0
        self._prev_tail = np.zeros(0, dtype=np.float32)
        self._overlap_seconds = LIVE_OVERLAP_SECONDS
        self._prev_torch_threads = None

        self._mic_level = 0.0
        self._system_level = 0.0
        self._mic_peak = 0.0
        self._system_peak = 0.0
        self._mic_peak_at = 0.0
        self._system_peak_at = 0.0
        self.chunk_started_at = None
        self.whisper_ready = False
        self.last_stt_note = ""

    def start(self):
        if not self.capture_mic and not self.capture_speaker:
            raise RuntimeError("마이크와 스피커가 모두 꺼져 있습니다. 설정에서 하나 이상 켜 주세요.")

        self._stop_event.clear()
        self.chunk_started_at = time.time()
        release_diarize_models()
        self._limit_torch_threads()

        def _warm_whisper():
            try:
                get_whisper_model()
                self.whisper_ready = True
                self.last_stt_note = "whisper_ready"
            except Exception as e:
                self.last_stt_note = f"whisper_load_error:{e}"
                if self.on_error:
                    self.on_error(f"Whisper 모델을 준비하지 못했습니다: {e}")

        threading.Thread(target=_warm_whisper, daemon=True).start()

        if self.capture_mic:
            def _init_stream_transcriber():
                try:
                    transcriber = LiveStreamTranscriber(sample_rate=self.sample_rate)
                    self._stream_transcriber = transcriber if transcriber.available else None
                except Exception:
                    self._stream_transcriber = None

            threading.Thread(target=_init_stream_transcriber, daemon=True).start()

        self._open_recording()
        try:
            if self.capture_mic:
                self._mic_stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    device=self.mic_device,
                    blocksize=max(512, int(self.sample_rate * 0.05)),
                    latency="high",
                    callback=self._mic_callback,
                )
                self._mic_stream.start()

            if self.capture_speaker:
                self._loopback_stop.clear()
                self._loopback_thread = threading.Thread(target=self._loopback_loop, daemon=True)
                self._loopback_thread.start()

            self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._process_thread = threading.Thread(target=self._process_loop, daemon=True)
            self._worker_thread.start()
            self._process_thread.start()
        except Exception:
            self._close_recording()
            if self._recording_path:
                try:
                    os.remove(self._recording_path)
                except OSError:
                    pass
            self._restore_torch_threads()
            raise

    def _limit_torch_threads(self):
        try:
            import torch

            self._prev_torch_threads = torch.get_num_threads()
            torch.set_num_threads(1)
        except Exception:
            self._prev_torch_threads = None

    def _restore_torch_threads(self):
        if self._prev_torch_threads is None:
            return
        try:
            import torch

            torch.set_num_threads(self._prev_torch_threads)
        except Exception:
            pass
        self._prev_torch_threads = None

    def _open_recording(self):
        handle, path = tempfile.mkstemp(prefix="live_session_", suffix=".wav")
        os.close(handle)
        self._recording_path = path
        self._recording_samples = 0
        self._recording_file = sf.SoundFile(
            path, mode="w", samplerate=self.sample_rate, channels=1, subtype="PCM_16"
        )

    def _write_recording(self, samples):
        if samples is None or len(samples) == 0:
            return
        with self._recording_lock:
            if self._recording_file is None:
                return
            self._recording_file.write(np.asarray(samples, dtype=np.float32).reshape(-1))

    def _close_recording(self):
        with self._recording_lock:
            if self._recording_file is not None:
                try:
                    self._recording_file.close()
                except Exception:
                    pass
                self._recording_file = None

    def get_levels(self):
        now = time.time()
        mic_peak = self._mic_peak * (0.5 ** (max(0.0, now - self._mic_peak_at) / 0.22))
        sys_peak = self._system_peak * (0.5 ** (max(0.0, now - self._system_peak_at) / 0.22))
        return {
            "mic": level_from_rms(max(self._mic_level, mic_peak)) if self.capture_mic else None,
            "system": level_from_rms(max(self._system_level, sys_peak)) if self.capture_speaker else None,
            "seconds_since_chunk_start": (
                round(time.time() - self.chunk_started_at, 1) if self.chunk_started_at else 0
            ),
            "whisper_ready": self.whisper_ready,
            "pending_chunks": self._chunk_queue.qsize(),
            "stt_lines": len(self._all_transcript_lines),
        }

    def streaming_available(self):
        return bool(self._stream_transcriber is not None and self._stream_transcriber.available)

    def get_partial(self):
        with self._partial_lock:
            return self._partial_text

    def _feed_partial(self, block):
        """마이크 블록을 Vosk에 흘려 넣어 부분 자막(빠른 미리보기)만 갱신한다.
        최종 전사는 항상 Whisper 결과(청크 처리/재처리)가 담당하고, 여기서 나온
        finals는 화면에 쓰지 않는다."""
        transcriber = self._stream_transcriber
        if transcriber is None:
            return
        try:
            _, partial = transcriber.feed(block)
        except Exception:
            return
        with self._partial_lock:
            self._partial_text = partial

    def _mic_callback(self, indata, frames, time_info, status):
        rms = float(np.sqrt(np.mean(np.square(indata)))) if len(indata) else 0.0
        self._mic_level = 0.55 * self._mic_level + 0.45 * rms
        if rms >= self._mic_peak:
            self._mic_peak = rms
            self._mic_peak_at = time.time()
        self._audio_queue.put(("mic", indata.copy().flatten()))

    def _loopback_loop(self):
        init_com_for_thread()
        try:
            speaker_name = self.speaker_name or soundcard.default_speaker().name
            mic = soundcard.get_microphone(speaker_name, include_loopback=True)
        except Exception as e:
            if self.on_error:
                self.on_error(f"시스템 사운드 캡처 장치를 찾지 못해 마이크만 녹음합니다: {e}")
            return

        try:
            with mic.recorder(samplerate=LOOPBACK_SAMPLE_RATE) as rec:
                while not self._loopback_stop.is_set():
                    data = rec.record(numframes=LOOPBACK_BLOCK_FRAMES)
                    mono = data.mean(axis=1) if data.ndim > 1 and data.shape[1] > 1 else data.flatten()
                    rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) else 0.0
                    self._system_level = 0.55 * self._system_level + 0.45 * rms
                    if rms >= self._system_peak:
                        self._system_peak = rms
                        self._system_peak_at = time.time()
                    resampled = resample_mono(mono, LOOPBACK_SAMPLE_RATE, self.sample_rate)
                    self._audio_queue.put(("loop", resampled))
        except Exception as e:
            if self.on_error:
                self.on_error(f"시스템 사운드 캡처 중 오류가 발생해 중단했습니다: {e}")
        finally:
            try:
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def _worker_loop(self):
        mic_blocks, loop_blocks = [], []
        next_flush = time.time() + self.chunk_seconds

        while not self._stop_event.is_set():
            remaining = next_flush - time.time()
            try:
                kind, block = self._audio_queue.get(timeout=min(0.5, max(0.01, remaining)))
                (mic_blocks if kind == "mic" else loop_blocks).append(block)
                if kind == "mic":
                    self._feed_partial(block)
            except queue.Empty:
                pass

            now = time.time()
            if now >= next_flush:
                if mic_blocks or loop_blocks:
                    self._commit_blocks(mic_blocks, loop_blocks)
                mic_blocks, loop_blocks = [], []
                next_flush = now + self.chunk_seconds
                self.chunk_started_at = now

        while True:
            try:
                kind, block = self._audio_queue.get_nowait()
                (mic_blocks if kind == "mic" else loop_blocks).append(block)
            except queue.Empty:
                break
        if mic_blocks or loop_blocks:
            self._commit_blocks(mic_blocks, loop_blocks, force_transcribe=True)

    def _commit_blocks(self, mic_blocks, loop_blocks, transcribe_min_duration=0.6, force_transcribe=False):
        mic_audio = np.concatenate(mic_blocks).astype(np.float32) if mic_blocks else np.zeros(0, dtype=np.float32)
        loop_audio = np.concatenate(loop_blocks).astype(np.float32) if loop_blocks else np.zeros(0, dtype=np.float32)
        mixed = mix_live_streams(mic_audio, loop_audio)
        time_offset = self._recording_samples / float(self.sample_rate)
        self._write_recording(mixed)
        self._recording_samples += len(mixed)
        if len(mixed) == 0:
            return
        if _frame_peak_rms(mixed) < SPEECH_RMS_MIN and not force_transcribe:
            return
        try:
            self._chunk_queue.put((mixed.copy(), time_offset), timeout=1.0)
        except queue.Full:
            try:
                self._chunk_queue.put((mixed.copy(), time_offset), timeout=5.0)
            except queue.Full:
                if self.on_error:
                    self.on_error("실시간 전사가 밀려 화면에는 건너뛰었습니다. 종료 후 전체 녹음에서 다시 전사합니다.")

    def _process_loop(self):
        while True:
            try:
                mixed, time_offset = self._chunk_queue.get(timeout=0.25)
            except queue.Empty:
                if self._stop_event.is_set() and (self._worker_thread is None or not self._worker_thread.is_alive()):
                    break
                continue
            self._transcribe_mixed(mixed, time_offset)

    def _transcribe_mixed(self, mixed, time_offset=0.0):
        if mixed is None or len(mixed) == 0:
            return
        if _frame_peak_rms(mixed) < SPEECH_RMS_MIN:
            return
        overlap_samples = int(self._overlap_seconds * self.sample_rate)
        overlap_duration = len(self._prev_tail) / float(self.sample_rate)
        combined = np.concatenate([self._prev_tail, mixed]) if len(self._prev_tail) else mixed
        self._prev_tail = mixed[-overlap_samples:] if len(mixed) > overlap_samples else mixed.copy()
        tmp_path = os.path.join(tempfile.gettempdir(), f"live_whisper_{int(time.time() * 1000)}.wav")
        chunk_lines = []
        try:
            sf.write(tmp_path, combined, self.sample_rate)
            boundary = time_offset
            raw_lines = transcribe_live_chunk(
                tmp_path,
                speaker_name="화자1",
                time_offset=boundary - overlap_duration,
                hint_terms=self.hint_terms,
                previous_lines=self._all_transcript_lines,
                drop_unreliable=True,
            )
            chunk_lines = [
                line for line in raw_lines if line[1] > boundary - 0.08 or line[0] >= boundary - 0.25
            ]
        except Exception as e:
            if self.on_error:
                self.on_error(str(e))
            return
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

        if chunk_lines:
            self._all_transcript_lines.extend(chunk_lines)
            self._maybe_refresh_summary_async()
        if self.on_chunk_processed:
            self.on_chunk_processed(chunk_lines, list(self._all_transcript_lines), None)

    def _maybe_refresh_summary_async(self):
        if not llm_configured():
            return
        with self._summary_lock:
            if self._summary_generating:
                return
            self._summary_generating = True

        def worker():
            try:
                full_prompt = build_rolling_prompt(self._all_transcript_lines, self._latest_minutes)
                summary = generate_minutes(full_prompt)
                self._latest_minutes = summary
                if self.on_chunk_processed:
                    self.on_chunk_processed([], list(self._all_transcript_lines), summary)
            except Exception:
                pass
            finally:
                with self._summary_lock:
                    self._summary_generating = False

        threading.Thread(target=worker, daemon=True).start()

    def stop_capture(self):
        """마이크만 멈추고, 밀린 실시간 STT는 기다리지 않는다. 전체 재전사가 대신한다."""
        self._stop_event.set()
        if self._mic_stream:
            self._mic_stream.stop()
            self._mic_stream.close()
            self._mic_stream = None
        self._loopback_stop.set()
        if self._loopback_thread:
            self._loopback_thread.join(timeout=5)
        if self._worker_thread:
            self._worker_thread.join(timeout=8)
        while True:
            try:
                self._chunk_queue.get_nowait()
            except queue.Empty:
                break
        if self._process_thread:
            self._process_thread.join(timeout=15)
        self._close_recording()
        self._restore_torch_threads()
        if self._stream_transcriber is not None:
            try:
                self._stream_transcriber.finish()
            except Exception:
                pass
            self._stream_transcriber = None
        with self._partial_lock:
            self._partial_text = ""

    def stop(self):
        self.stop_capture()
        return self.finalize()

    def finalize(self, progress_cb=None):
        return self._finalize_result(progress_cb=progress_cb)

    def _finalize_result(self, progress_cb=None):
        path = self._recording_path
        if path and os.path.isfile(path) and os.path.getsize(path) > 1600:
            try:
                return process_audio_file(
                    path,
                    progress_cb=progress_cb,
                    num_speakers=self.num_speakers,
                    hint_terms=self.hint_terms,
                )
            except Exception as e:
                if self.on_error:
                    self.on_error(f"종료 후 전체 전사에 실패해 실시간 결과를 사용합니다: {e}")
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        elif path:
            try:
                os.remove(path)
            except OSError:
                pass

        if self._all_transcript_lines and llm_configured():
            try:
                full_prompt = build_rolling_prompt(self._all_transcript_lines, self._latest_minutes)
                self._latest_minutes = generate_minutes(full_prompt)
            except Exception:
                pass
        return self.build_result()

    def build_result(self):
        """녹음 종료 후 전체 재처리(process_audio_file)가 실패했을 때만 쓰는 폴백.
        실시간 경로는 화자분리를 하지 않으므로(모든 줄이 speaker_name="화자1" 고정)
        진짜 화자 구분 없이 임시 전사만 담는다 — diarized=False로 그 사실을 알린다."""
        transcript_text = format_transcript_text(self._all_transcript_lines)
        prompt = build_prompt(transcript_text)
        speakers = sorted({line[2] for line in self._all_transcript_lines})
        display_names = {name: name for name in speakers}
        return {
            "display_names": display_names,
            "pitch_by_label": {},
            "transcript_lines": list(self._all_transcript_lines),
            "transcript_text": transcript_text,
            "prompt": prompt,
            "minutes": self._latest_minutes,
            "diarized": False,
        }
