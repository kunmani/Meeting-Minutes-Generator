import math
import os
import queue
import tempfile
import threading
import time
from datetime import datetime

# pyannote.audio(오디오 파일 읽기)는 내부적으로 torchcodec을 필수로 쓰는데,
# torchcodec은 FFmpeg 공유 라이브러리(DLL)를 실행 중에 동적으로 찾아서 로드한다.
# 이 프로젝트가 돌아가는 PC/VDI에 FFmpeg가 따로 설치되어 있지 않으면 "Could not
# load this library: libtorchcodec_core*.dll" 에러로 화자분리·피치추정이 전부
# 실패한다 (사내망 배포 환경에는 FFmpeg가 아예 없을 가능성이 높음). 그래서 FFmpeg
# 공유 라이브러리를 프로젝트에 함께 담아두고(ffmpeg_bin/), pyannote.audio를
# import하기 전에 미리 PATH/DLL 검색 경로에 추가해 어떻게 실행하든 항상 찾도록 한다.
_FFMPEG_BIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ffmpeg_bin")
if os.path.isdir(_FFMPEG_BIN_DIR):
    os.environ["PATH"] = _FFMPEG_BIN_DIR + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(_FFMPEG_BIN_DIR)
        except OSError:
            pass


def _register_dll_dir(path):
    if not path or not os.path.isdir(path):
        return
    os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(path)
        except OSError:
            pass


# faster-whisper(ctranslate2)가 GPU(large-v3)로 추론할 때 cuBLAS/cuDNN DLL이 필요한데,
# 시스템에 CUDA Toolkit이 따로 설치되어 있지 않으면 "cublas64_12.dll is not found or
# cannot be loaded" 에러로 전사가 실패한다 (모델 로드는 되지만 실제 추론 시점에야 필요해서
# 뒤늦게 실패한다). pip로 설치한 nvidia-cublas-cu12/nvidia-cudnn-cu12 패키지에 포함된
# DLL을 찾아 미리 등록해둔다. GPU가 없는 환경(예: 사내망 VDI)에는 이 패키지들이 설치되어
# 있지 않을 수 있는데, 그 경우 _get_whisper_model()이 애초에 CPU 모드를 선택하므로 상관없다.
for _nvidia_pkg in ("nvidia.cublas", "nvidia.cudnn"):
    try:
        _mod = __import__(_nvidia_pkg, fromlist=["_"])
        # nvidia.cublas/nvidia.cudnn은 __init__.py가 없는 네임스페이스 패키지라
        # __file__이 None이다 — __path__로 설치 위치를 찾는다.
        _pkg_dir = next(iter(_mod.__path__), None)
        if _pkg_dir:
            _register_dll_dir(os.path.join(_pkg_dir, "bin"))
    except ImportError:
        pass

import librosa
import numpy as np
import pythoncom
import requests
import sounddevice as sd
import soundcard
import soundfile as sf
from faster_whisper import WhisperModel
from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Mm, Pt
from pyannote.audio import Audio, Pipeline
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from scipy.signal import resample as scipy_resample
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

# EXAONE(사내망)이 아직 연결되지 않은 로컬 개발 환경에서 자동 처리 흐름을 바로
# 테스트할 수 있도록, 로컬 Ollama(qwen3:8b)를 기본값으로 사용한다. EXAONE이
# 설정되면 generate_minutes()가 EXAONE을 우선 사용하므로 이 기본값은 무시된다.
os.environ.setdefault("OLLAMA_MODEL", "qwen3:8b")
os.environ.setdefault("OLLAMA_HOST", "http://localhost:11434")

# 남자/여자 판별용 평균 피치(F0) 경계값 (Hz). 정확한 성별 인식이 아니라
# 화자 레이블을 사람이 읽기 편하게 표시하기 위한 대략적인 참고 수치.
GENDER_PITCH_THRESHOLD_HZ = 165

PROMPT_TEMPLATE = """다음은 회의 녹음을 화자분리 + 음성인식(STT)한 결과입니다. 화자 레이블은 실제 이름이 아니라 임시로 붙은 표시이니, 대화 맥락을 보고 자연스럽게 참고만 하세요.

아래 형식으로 회의록을 작성해주세요:

## 회의 요약
(전체 대화를 3~5줄로 요약)

## 안건별 정리
(대화에서 다뤄진 주제/안건별로 나눠서 정리. 안건이 명확하지 않으면 대화 흐름 순서대로 정리)

## 결정사항
(합의되거나 확정된 내용. 없으면 "결정사항 없음"이라고 표시)

## 액션아이템
(담당자 - 할 일 - 기한 형식으로. 담당자/기한이 대화에서 언급 안 됐으면 "미정"으로 표시. 액션아이템이 없으면 "없음"이라고 표시)

---전사 결과---
{transcript}
"""

_diarize_pipeline = None
_whisper_model = None


def _get_diarize_pipeline():
    global _diarize_pipeline
    if _diarize_pipeline is None:
        _diarize_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
    return _diarize_pipeline


def _whisper_gpu_available():
    """faster-whisper(ctranslate2)가 실제로 쓸 수 있는 GPU가 있는지 확인한다.
    torch.cuda.is_available()이 아니라 ctranslate2 자체의 CUDA 인식을 쓰는 이유:
    faster-whisper는 PyTorch가 아니라 ctranslate2 엔진으로 동작해서, torch가
    CPU 전용 빌드로 설치돼 있어도(예: pyannote용) ctranslate2는 별도로 GPU를
    쓸 수 있다. 이 값은 로컬 개발 PC(GPU 있음)와 GPU가 없을 가능성이 높은
    사내망 VDI 양쪽에서 자동으로 알맞게 동작하도록 하드코딩하지 않는다."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        if _whisper_gpu_available():
            # GPU가 있으면 large-v3로 정확도를 높인다 (medium 대비 특히 고유명사/숫자 인식이 좋아짐).
            # 최초 실행 시 모델 파일(약 3GB)을 한 번 받아야 한다.
            _whisper_model = WhisperModel("large-v3", device="cuda", compute_type="float16")
        else:
            # GPU가 없으면(예: 사내망 VDI) large-v3는 실시간 처리에 너무 느려서
            # 기존처럼 medium + CPU + int8 양자화로 속도를 우선한다.
            _whisper_model = WhisperModel("medium", device="cpu", compute_type="int8")
    return _whisper_model


def diarize_and_transcribe(audio_file, progress_cb=None, num_speakers=None, hint_terms=None):
    if progress_cb:
        progress_cb("화자분리 모델 로드 중...")
    diarize_pipeline = _get_diarize_pipeline()

    if progress_cb:
        progress_cb("화자분리 진행 중...")
    # 참석자 수를 알고 있으면 힌트로 넘겨서 화자분리 정확도를 높인다. 모르면
    # (num_speakers=None) 기존처럼 모델이 스스로 화자 수를 추정한다.
    diarize_kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    diarization = diarize_pipeline(audio_file, **diarize_kwargs).speaker_diarization

    if progress_cb:
        progress_cb("음성인식(STT) 모델 로드 중...")
    whisper_model = _get_whisper_model()

    if progress_cb:
        progress_cb("음성인식(STT) 진행 중...")
    segments, _ = whisper_model.transcribe(
        audio_file,
        beam_size=5,
        language="ko",  # 언어 자동감지에 맡기면 짧거나 조용한 구간에서 엉뚱한 언어로 오인식할 수 있음
        vad_filter=True,  # 무음/잡음 구간을 걸러서 Whisper가 없는 말을 지어내는 현상을 줄임
        initial_prompt=hint_terms or None,  # 참석자 이름/용어를 미리 알려주면 고유명사 인식률이 올라감
    )

    return diarization, list(segments)


def estimate_speaker_pitch(diarization, audio_file, progress_cb=None):
    """화자별 발화 구간을 모아 평균 피치(F0)를 추정한다."""
    if progress_cb:
        progress_cb("화자 목소리 특성(피치) 분석 중...")

    audio_loader = Audio(sample_rate=16000, mono=True)
    labels = sorted({spk for _, _, spk in diarization.itertracks(yield_label=True)})

    pitch_by_label = {}
    for label in labels:
        freqs = []
        for turn, _, spk in diarization.itertracks(yield_label=True):
            if spk != label or turn.duration < 0.3:
                continue
            # mode="pad": 화자 구간(turn)이 반올림 오차로 실제 오디오 길이를 살짝 넘어가는 경우
            # (특히 짧은 실시간 청크에서 자주 발생) 에러 대신 무음으로 채운다. 기본값(mode="raise")은
            # 이럴 때 ValueError를 던져서 "requested chunk with end time ... greater than ... duration"
            # 에러가 반복적으로 화면에 표시되는 원인이었다.
            waveform, sr = audio_loader.crop(audio_file, turn, mode="pad")
            y = waveform.numpy()[0]
            f0, _, _ = librosa.pyin(y, fmin=65, fmax=400, sr=sr)
            f0 = f0[~np.isnan(f0)]
            freqs.extend(f0.tolist())
        pitch_by_label[label] = float(np.median(freqs)) if freqs else None

    return pitch_by_label


def build_speaker_display_names(diarization, pitch_by_label):
    """SPEAKER_00 등의 임시 레이블을 등장 순서 기준 남자1/여자1 형식으로 변환."""
    first_appearance = {}
    for turn, _, spk in diarization.itertracks(yield_label=True):
        if spk not in first_appearance or turn.start < first_appearance[spk]:
            first_appearance[spk] = turn.start

    ordered_labels = sorted(first_appearance, key=lambda l: first_appearance[l])

    gender_counts = {"남자": 0, "여자": 0}
    display_names = {}
    for label in ordered_labels:
        pitch = pitch_by_label.get(label)
        gender = "남자" if (pitch is not None and pitch < GENDER_PITCH_THRESHOLD_HZ) else "여자"
        gender_counts[gender] += 1
        display_names[label] = f"{gender}{gender_counts[gender]}"

    return display_names


def speaker_at(diarization, t):
    best_label, best_overlap = None, 0.0
    nearest_label, nearest_dist = "UNKNOWN", float("inf")
    for turn, _, label in diarization.itertracks(yield_label=True):
        overlap = max(0.0, min(turn.end, t + 0.001) - max(turn.start, t))
        if overlap > best_overlap:
            best_overlap, best_label = overlap, label
        dist = max(0.0, turn.start - t, t - turn.end)
        if dist < nearest_dist:
            nearest_dist, nearest_label = dist, label
    return best_label if best_label else nearest_label


def build_transcript_lines(diarization, segments, display_names):
    """(시작초, 끝초, 화자표시명, 문장) 튜플 리스트를 반환한다."""
    lines = []
    for seg in segments:
        mid = (seg.start + seg.end) / 2
        label = speaker_at(diarization, mid)
        display = display_names.get(label, label)
        lines.append((seg.start, seg.end, display, seg.text.strip()))
    return lines


def format_transcript_text(transcript_lines):
    return "\n".join(
        f"[{start:.2f}s -> {end:.2f}s] {speaker}: {text}"
        for start, end, speaker, text in transcript_lines
    )


def build_prompt(transcript_text):
    return PROMPT_TEMPLATE.format(transcript=transcript_text)


# 실시간 회의가 길어지면(몇 시간 단위) 전체 전사를 매번 통째로 프롬프트에 넣는 게
# 비효율적이고, 결국 LLM의 컨텍스트 길이를 넘길 수도 있다. 이 길이를 넘으면
# "이전 요약 + 최근 전사"만 넘기는 롤링(rolling) 방식으로 전환한다.
ROLLING_SUMMARY_CHAR_THRESHOLD = 6000
ROLLING_RECENT_LINE_COUNT = 40

ROLLING_PROMPT_TEMPLATE = """다음은 진행 중인 회의의 지금까지 요약과, 그 이후 새로 이어진 대화 전사입니다.
아래 회의록 형식을 유지하면서 기존 요약 내용에 새 전사 내용을 자연스럽게 반영해 전체 회의록을 다시 작성해주세요.
화자 레이블은 실제 이름이 아니라 임시로 붙은 표시이니, 대화 맥락을 보고 자연스럽게 참고만 하세요.

아래 형식으로 회의록을 작성해주세요:

## 회의 요약
(전체 대화를 3~5줄로 요약)

## 안건별 정리
(대화에서 다뤄진 주제/안건별로 나눠서 정리. 안건이 명확하지 않으면 대화 흐름 순서대로 정리)

## 결정사항
(합의되거나 확정된 내용. 없으면 "결정사항 없음"이라고 표시)

## 액션아이템
(담당자 - 할 일 - 기한 형식으로. 담당자/기한이 대화에서 언급 안 됐으면 "미정"으로 표시. 액션아이템이 없으면 "없음"이라고 표시)

---지금까지의 요약---
{previous_summary}

---새로 이어진 전사 내용---
{transcript}
"""


def build_rolling_prompt(all_lines, previous_summary):
    """전체 전사가 짧으면 기존 방식대로 통째로 넘기고, 길면(ROLLING_SUMMARY_CHAR_THRESHOLD
    초과) '이전 요약 + 최근 ROLLING_RECENT_LINE_COUNT줄'만 넘겨서 프롬프트가 회의
    시간에 비례해 무한정 길어지지 않게 한다."""
    full_text = format_transcript_text(all_lines)
    if len(full_text) <= ROLLING_SUMMARY_CHAR_THRESHOLD or not previous_summary:
        return build_prompt(full_text)

    recent_text = format_transcript_text(all_lines[-ROLLING_RECENT_LINE_COUNT:])
    return ROLLING_PROMPT_TEMPLATE.format(previous_summary=previous_summary, transcript=recent_text)


def exaone_configured():
    return "EXAONE_API_URL" in os.environ and "EXAONE_API_KEY" in os.environ


def call_exaone_api(prompt):
    """
    TODO: 사내 EXAONE API 연동. VDI에서 API 키/엔드포인트 확보 후
    사내 API 문서의 실제 요청/응답 스펙(엔드포인트, 인증 헤더, 필드명)에 맞게 아래를 수정할 것.
    지금은 자리표시자(placeholder) 형태로만 작성됨.
    """
    api_url = os.environ["EXAONE_API_URL"]
    api_key = os.environ["EXAONE_API_KEY"]

    response = requests.post(
        api_url,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"prompt": prompt},  # TODO: 실제 EXAONE API 요청 스펙에 맞게 수정
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["text"]  # TODO: 실제 응답 필드명에 맞게 수정


def ollama_configured():
    return bool(os.environ.get("OLLAMA_MODEL"))


def list_ollama_models(host=None):
    """설정 화면에서 Ollama 모델을 드롭다운으로 고를 수 있도록, 로컬에 설치된 모델 목록을 조회."""
    host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    response = requests.get(f"{host}/api/tags", timeout=5)
    response.raise_for_status()
    return [m["name"] for m in response.json().get("models", [])]


def call_ollama_api(prompt):
    """로컬 Ollama(qwen3:8b 등)로 회의록 생성. EXAONE 연결 전, 로컬 PC에서 자동 처리 흐름을 테스트하기 위한 용도."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL", "qwen3:8b")

    response = requests.post(
        f"{host}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False, "think": False},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def llm_configured():
    return exaone_configured() or ollama_configured()


def generate_minutes(prompt):
    """설정된 LLM 백엔드로 회의록을 생성한다. EXAONE이 설정되어 있으면 우선 사용, 아니면 Ollama."""
    if exaone_configured():
        return call_exaone_api(prompt)
    if ollama_configured():
        return call_ollama_api(prompt)
    raise RuntimeError("연결된 LLM 백엔드(EXAONE/Ollama)가 없습니다.")


def process_audio_file(audio_file, progress_cb=None, num_speakers=None, hint_terms=None):
    """오디오 파일 하나를 받아 화자 매핑 + 병합 전사 + 프롬프트까지 만들어 반환.
    num_speakers(참석자 수)와 hint_terms(참석자 이름/용어)를 알고 있으면 화자분리와
    전사 정확도를 높이는 힌트로 사용한다. 둘 다 선택 사항이다."""
    diarization, segments = diarize_and_transcribe(
        audio_file, progress_cb, num_speakers=num_speakers, hint_terms=hint_terms
    )
    pitch_by_label = estimate_speaker_pitch(diarization, audio_file, progress_cb)
    display_names = build_speaker_display_names(diarization, pitch_by_label)

    if progress_cb:
        progress_cb("전사 결과 병합 중...")
    transcript_lines = build_transcript_lines(diarization, segments, display_names)
    transcript_text = format_transcript_text(transcript_lines)
    prompt = build_prompt(transcript_text)

    minutes = None
    if llm_configured():
        if progress_cb:
            progress_cb("AI로 회의록 생성 중...")
        try:
            minutes = generate_minutes(prompt)
        except Exception as e:
            if progress_cb:
                progress_cb(f"회의록 생성 실패 ({e}) — 프롬프트만 제공합니다.")

    return {
        "display_names": display_names,
        "pitch_by_label": pitch_by_label,
        "transcript_lines": transcript_lines,
        "transcript_text": transcript_text,
        "prompt": prompt,
        "minutes": minutes,
    }


# ----------------------------------------------------------------------
# 실시간 녹음 처리
#
# pyannote 파이프라인은 스트리밍용으로 설계되지 않았기 때문에, 녹음을
# 일정 길이(청크)로 잘라 각 청크에 대해 화자분리+전사를 독립적으로 돌린다.
# 화자 레이블은 청크마다 새로 매겨지므로, 청크 간에도 "같은 사람"으로
# 유지되도록 화자별 평균 피치(F0)로 근사 매칭한다. 완벽한 화자 인식은
# 아니지만, 진짜 스트리밍 화자분리 모델 없이 CPU 환경에서 시도할 수 있는
# 현실적인 절충안이다.
# ----------------------------------------------------------------------


_embedding_inference = None
_embedding_unavailable = False


def _get_embedding_inference():
    """화자 임베딩(성문 벡터) 모델을 지연 로드한다. 최초 실행 시 오프라인이거나
    모델을 못 받는 환경(폐쇄망 등)이면 조용히 None을 반환해서, 호출부가 기존
    피치(F0) 기반 매칭으로 자연스럽게 대체하도록 한다. 한 번 실패하면 매 청크마다
    다시 시도하며 시간을 낭비하지 않도록 실패 상태를 기억해둔다."""
    global _embedding_inference, _embedding_unavailable
    if _embedding_unavailable:
        return None
    if _embedding_inference is None:
        try:
            from pyannote.audio import Inference, Model

            model = Model.from_pretrained("pyannote/embedding")
            _embedding_inference = Inference(model, window="whole")
        except Exception:
            _embedding_unavailable = True
            return None
    return _embedding_inference


def estimate_speaker_embeddings(diarization, audio_file):
    """화자별 발화 구간을 모아 평균 성문(음성) 임베딩 벡터를 추정한다.
    청크마다 새로 매겨지는 화자 레이블을 같은 사람으로 이어 붙일 때, 피치(F0)는
    성별 수준의 대략적인 구분만 가능하지만 임베딩은 코사인 유사도로 훨씬
    정확하게 "같은 목소리"를 구분할 수 있다."""
    inference = _get_embedding_inference()
    if inference is None:
        return None

    labels = sorted({spk for _, _, spk in diarization.itertracks(yield_label=True)})
    embeddings = {}
    for label in labels:
        vectors = []
        for turn, _, spk in diarization.itertracks(yield_label=True):
            if spk != label or turn.duration < 0.3:
                continue
            try:
                vec = np.asarray(inference.crop(audio_file, turn)).reshape(-1)
                vectors.append(vec)
            except Exception:
                continue
        embeddings[label] = np.mean(vectors, axis=0) if vectors else None
    return embeddings


def _cosine_similarity(a, b):
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SpeakerRegistry:
    """청크 간 화자 동일성을 유지하는 레지스트리.

    화자 임베딩(성문 벡터)이 있으면 코사인 유사도로 우선 매칭하고(더 정확함),
    임베딩이 없거나(모델 로드 실패 등) 유사도가 임계값에 못 미치면 기존 방식대로
    피치(F0) 유사도로 대체 매칭한다.
    """

    def __init__(self, match_tolerance_hz=35, embedding_similarity_threshold=0.75):
        self.match_tolerance_hz = match_tolerance_hz
        self.embedding_similarity_threshold = embedding_similarity_threshold
        self._entries = []  # [{"name": str, "gender": str, "pitches": [float], "embeddings": [np.ndarray]}]
        self._gender_counts = {"남자": 0, "여자": 0, "화자": 0}

    def resolve(self, pitch, embedding=None):
        if embedding is not None:
            best_entry, best_sim = None, None
            for entry in self._entries:
                if not entry["embeddings"]:
                    continue
                mean_vec = np.mean(entry["embeddings"], axis=0)
                sim = _cosine_similarity(mean_vec, embedding)
                if sim >= self.embedding_similarity_threshold and (best_sim is None or sim > best_sim):
                    best_entry, best_sim = entry, sim
            if best_entry:
                best_entry["embeddings"].append(embedding)
                if pitch is not None:
                    best_entry["pitches"].append(pitch)
                return best_entry["name"]

        if pitch is None:
            self._gender_counts["화자"] += 1
            name = f"화자{self._gender_counts['화자']}"
            self._entries.append(
                {"name": name, "gender": "화자", "pitches": [], "embeddings": [embedding] if embedding is not None else []}
            )
            return name

        best_entry, best_diff = None, None
        for entry in self._entries:
            if not entry["pitches"]:
                continue
            avg = sum(entry["pitches"]) / len(entry["pitches"])
            diff = abs(avg - pitch)
            if diff <= self.match_tolerance_hz and (best_diff is None or diff < best_diff):
                best_entry, best_diff = entry, diff

        if best_entry:
            best_entry["pitches"].append(pitch)
            if embedding is not None:
                best_entry["embeddings"].append(embedding)
            return best_entry["name"]

        gender = "남자" if pitch < GENDER_PITCH_THRESHOLD_HZ else "여자"
        self._gender_counts[gender] += 1
        name = f"{gender}{self._gender_counts[gender]}"
        self._entries.append(
            {"name": name, "gender": gender, "pitches": [pitch], "embeddings": [embedding] if embedding is not None else []}
        )
        return name

    def pitch_summary(self):
        return {
            e["name"]: (sum(e["pitches"]) / len(e["pitches"]) if e["pitches"] else None)
            for e in self._entries
        }


def process_audio_chunk(chunk_file, registry, time_offset=0.0, num_speakers=None, hint_terms=None):
    """짧은 오디오 청크 하나를 화자분리+전사하고, registry로 전역 화자명을 매긴다."""
    diarize_pipeline = _get_diarize_pipeline()
    diarize_kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    diarization = diarize_pipeline(chunk_file, **diarize_kwargs).speaker_diarization

    whisper_model = _get_whisper_model()
    segments, _ = whisper_model.transcribe(
        chunk_file, beam_size=5, language="ko", vad_filter=True, initial_prompt=hint_terms or None
    )
    segments = list(segments)

    local_pitch = estimate_speaker_pitch(diarization, chunk_file)
    local_embeddings = estimate_speaker_embeddings(diarization, chunk_file) or {}
    local_to_global = {
        label: registry.resolve(pitch, local_embeddings.get(label)) for label, pitch in local_pitch.items()
    }

    lines = []
    for seg in segments:
        mid = (seg.start + seg.end) / 2
        local_label = speaker_at(diarization, mid)
        global_name = local_to_global.get(local_label, "화자?")
        lines.append((seg.start + time_offset, seg.end + time_offset, global_name, seg.text.strip()))
    return lines


LOOPBACK_SAMPLE_RATE = 48000
LOOPBACK_BLOCK_FRAMES = 2048

# 실시간 청크를 고정 길이로만 자르면 문장 중간에서 끊기기 쉽다. 정식 VAD 모델을
# 새로 도입하는 대신, 이미 계산 중인 마이크/시스템 사운드 레벨(RMS)을 이용해
# "말이 잠깐 멈춘 지점"에서 조금 더 일찍 끊는다. chunk_seconds(기본 6초)는 계속
# 말이 이어질 때를 위한 최대 길이(안전장치)로 그대로 남겨둔다.
SILENCE_RMS_THRESHOLD = 0.008  # 대략적인 무음 판정 기준 (환경 잡음에 따라 다를 수 있음)
MIN_CHUNK_SECONDS = 2.5  # 너무 잘게 쪼개지지 않도록 최소한 이만큼은 채운다
SILENCE_HOLD_SECONDS = 0.6  # 이 시간 이상 조용하면 "말이 끝났다"고 보고 조기 종료


def _resample_mono(samples, orig_sr, target_sr):
    if orig_sr == target_sr or len(samples) == 0:
        return samples.astype(np.float32)
    target_len = max(1, int(round(len(samples) * target_sr / orig_sr)))
    return scipy_resample(samples, target_len).astype(np.float32)


def _pad_to_length(samples, length):
    if len(samples) < length:
        return np.pad(samples, (0, length - len(samples)))
    return samples


def _level_from_rms(rms):
    """RMS 값을 0~1 레벨 막대용 값으로 변환. 사람 청감/오디오 신호는 로그 스케일이라
    (조용한 소리와 큰 소리 차이가 몇 자릿수 단위) 단순 선형 배율로는 마이크 레벨이
    거의 안 보였음 — dB 기준으로 -55dB(거의 무음) ~ -10dB(또렷한 말소리)를 0~1로 매핑."""
    if rms <= 1e-6:
        return 0.0
    db = 20 * math.log10(rms)
    normalized = (db + 55) / 45
    return max(0.0, min(1.0, normalized))


def _init_com_for_thread():
    """soundcard(WASAPI, COM 기반)를 메인 스레드가 아닌 곳에서 쓰려면 그 스레드에서
    COM을 명시적으로 초기화해야 함. 안 하면 'Error 0x800401f0'(CO_E_NOTINITIALIZED)로
    조용히 실패해서 레벨이 0으로 고정된 채 아무 반응도 없는 것처럼 보인다."""
    try:
        pythoncom.CoInitialize()
    except Exception:
        pass


def list_audio_devices():
    """설정 화면에서 마이크/스피커(시스템 사운드 캡처용)를 고를 수 있도록 목록을 반환.
    같은 물리 장치가 여러 오디오 API(MME/WASAPI/DirectSound 등)로 중복 표시되는 걸
    막기 위해 이름 기준으로 중복 제거한다. 이름만으로 sounddevice에 장치를 지정하면
    같은 이름이 여러 API에 걸쳐 있을 때 "Multiple input devices found" 오류가 나므로,
    반드시 고유한 장치 index를 함께 내려준다.
    """
    mics = {}
    default_in = sd.default.device[0]
    for info in sd.query_devices():
        if info["max_input_channels"] > 0 and info["name"] not in mics:
            mics[info["name"]] = {"index": info["index"], "default": info["index"] == default_in}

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
    """녹음-재생 테스트에서 스피커로 실제 소리를 내보낼 때 쓸 sounddevice 출력 장치 index를 찾는다.
    soundcard(루프백용)와 sounddevice(재생용)는 서로 다른 장치 목록을 쓰므로 이름으로 다시 매칭한다.
    이름이 겹치는 경우 WASAPI를 우선한다."""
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
    """설정 화면에서 마이크/스피커를 실제로 선택해 소리가 잡히는지 미리 테스트하기 위한 용도.
    화자분리/전사 없이 입력 레벨(RMS)만 추적한다.
    """

    def __init__(self, kind, device=None):
        self.kind = kind  # "mic" | "speaker"
        self.device = device  # mic: sounddevice 장치 index(int) / speaker: soundcard 장치 이름(str)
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
        _init_com_for_thread()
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
        return {"level": _level_from_rms(self.level), "error": self.error}

    def stop(self):
        self._stop_event.set()
        if self._stream:
            self._stream.stop()
            self._stream.close()
        if self._thread:
            self._thread.join(timeout=3)


class RecordPlaybackTester:
    """설정 화면에서 "마이크로 몇 초 녹음 → 스피커로 재생"을 눌러서, 그 마이크가
    실제로 목소리를 잘 담는지/스피커로 잘 들리는지 귀로 직접 확인하기 위한 용도."""

    def __init__(self, mic_index=None, speaker_name=None, duration=3):
        self.mic_index = mic_index
        self.speaker_name = speaker_name
        self.duration = duration
        self.status = "recording"  # recording -> playing -> done -> error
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
            # 스피커 장치가 지원하는 실제 샘플레이트로 재생해야 함 (예: 44100 대신 48000만 지원하는
            # 장치가 많음) — 다르면 재생 전에 리샘플링한다.
            play_sr = int(sd.query_devices(speaker_index)["default_samplerate"]) if speaker_index is not None else record_sr
            audio_to_play = _resample_mono(recording.flatten(), record_sr, play_sr) if play_sr != record_sr else recording
            sd.play(audio_to_play, samplerate=play_sr, device=speaker_index)
            sd.wait()

            self.status = "done"
        except Exception as e:
            self.error = str(e)
            self.status = "error"

    def get_status(self):
        return {"status": self.status, "error": self.error}


class LiveMeetingSession:
    """녹음하면서 일정 간격(청크)마다 화자분리+전사를 갱신하는 세션.

    include_system_audio=True로 켜면 마이크 입력뿐 아니라 스피커로 나오는 소리
    (WASAPI 루프백)까지 함께 녹음한다. 화상회의처럼 상대방 목소리가 마이크가
    아니라 스피커를 통해 들어오는 경우를 위한 옵션.

    이 옵션이 켜져 있을 때는 마이크와 시스템 사운드를 섞지 않고 각각 따로
    화자분리한다 (두 오디오를 더해서 하나로 합친 뒤 diarize하면 목소리 톤만으로
    다시 구분해야 해서 부정확함). 마이크 쪽을 "항상 나 한 명"으로 고정해봤지만
    실제로는 헤드셋 없이 스피커로 재생하면 상대방 목소리가 마이크에도 그대로
    들어오는 경우(음향 누설)가 많아서, 마이크도 시스템 사운드와 마찬가지로
    화자분리를 돌린다 — 실제로 한 명뿐이면 자연히 화자 1명으로 수렴하고, 여러
    목소리가 섞여 있으면 제대로 나뉜다. 두 스트림 모두 같은 SpeakerRegistry를
    공유해서, 같은 사람이 양쪽에 걸쳐 나와도 이름이 유지된다.
    """

    def __init__(
        self,
        chunk_seconds=6,
        sample_rate=16000,
        include_system_audio=False,
        mic_device=None,
        speaker_name=None,
        num_speakers=None,
        hint_terms=None,
        on_chunk_processed=None,
        on_error=None,
    ):
        self.chunk_seconds = chunk_seconds
        self.sample_rate = sample_rate
        self.include_system_audio = include_system_audio
        raw_mic_device = mic_device if mic_device is not None else os.environ.get("MIC_DEVICE") or None
        self.mic_device = int(raw_mic_device) if raw_mic_device is not None and str(raw_mic_device).strip() != "" else None
        self.speaker_name = speaker_name or os.environ.get("SPEAKER_DEVICE") or None
        self.num_speakers = num_speakers  # 참석자 수를 알면 화자분리 힌트로 사용 (선택)
        self.hint_terms = hint_terms  # 참석자 이름/용어 힌트, Whisper initial_prompt로 사용 (선택)
        self.on_chunk_processed = on_chunk_processed  # (chunk_lines, all_lines, latest_summary) -> None
        self.on_error = on_error  # (message) -> None

        self._audio_queue = queue.Queue()  # (kind, np.ndarray mono @ sample_rate) 튜플
        self._mic_stream = None
        self._loopback_thread = None
        self._loopback_stop = threading.Event()
        self._worker_thread = None
        self._stop_event = threading.Event()

        self._registry = SpeakerRegistry()
        self._all_transcript_lines = []
        self._elapsed_offset = 0.0
        self._latest_minutes = None
        # 청크를 완전히 독립적으로 잘라 처리하면 문장이 청크 경계에 걸릴 때
        # (예: "...다음 안건은" | "매출입니다" 로 쪼개짐) 양쪽 다 잘못 인식되기
        # 쉽다. 이전 청크의 마지막 1초를 이번 청크 앞에 붙여서 모델에 더 넓은
        # 문맥을 주고, 겹친 구간에서 나온 결과는(이전 청크에서 이미 냈으므로)
        # 버린다. 화자 매칭(SpeakerRegistry)에도 약간의 문맥이 더 들어가는 효과가 있다.
        self._overlap_seconds = 1.0
        self._prev_single_tail = np.zeros(0, dtype=np.float32)  # include_system_audio=False일 때 쓰는 단일 스트림용
        self._prev_mic_tail = np.zeros(0, dtype=np.float32)  # include_system_audio=True일 때 마이크 스트림용
        self._prev_loop_tail = np.zeros(0, dtype=np.float32)  # include_system_audio=True일 때 시스템 사운드 스트림용
        # 매 청크(6초)마다 전체 회의록을 LLM으로 재생성하면 그 호출이 끝날 때까지
        # 다음 오디오 청크의 화자분리/전사가 밀리면서, 회의가 길어질수록 실시간
        # 전사가 점점 뒤처지는 문제가 있었다. 요약 생성은 별도 스레드에서 돌리고,
        # 이전 생성이 끝나기 전에는 새로 시작하지 않아 전사 파이프라인을 막지 않는다.
        self._summary_lock = threading.Lock()
        self._summary_generating = False

        # 실제로 녹음이 되고 있는지 화면에서 바로 확인할 수 있도록, 청크 처리를
        # 기다리지 않고도 즉시 갱신되는 입력 레벨(0~1 근사치)을 추적한다.
        self._mic_level = 0.0
        self._system_level = 0.0
        self.chunk_started_at = None

    def start(self):
        self._stop_event.clear()
        self.chunk_started_at = time.time()

        self._mic_stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.mic_device,
            callback=self._mic_callback,
        )
        self._mic_stream.start()

        if self.include_system_audio:
            self._loopback_stop.clear()
            self._loopback_thread = threading.Thread(target=self._loopback_loop, daemon=True)
            self._loopback_thread.start()

        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def get_levels(self):
        return {
            "mic": _level_from_rms(self._mic_level),
            "system": _level_from_rms(self._system_level) if self.include_system_audio else None,
            "seconds_since_chunk_start": (
                round(time.time() - self.chunk_started_at, 1) if self.chunk_started_at else 0
            ),
        }

    def _mic_callback(self, indata, frames, time_info, status):
        rms = float(np.sqrt(np.mean(np.square(indata)))) if len(indata) else 0.0
        self._mic_level = 0.6 * self._mic_level + 0.4 * rms
        self._audio_queue.put(("mic", indata.copy().flatten()))

    def _loopback_loop(self):
        """스피커로 나오는 소리(다른 참가자 목소리 등)를 soundcard 라이브러리로 캡처.

        sounddevice(PortAudio)의 WasapiSettings는 이 환경에 설치된 버전에서
        루프백 옵션을 지원하지 않아서, 루프백 전용 라이브러리인 soundcard를 사용.
        soundcard는 COM(WASAPI) 기반이라 이 스레드에서 COM을 직접 초기화해야
        동작한다 (안 하면 CO_E_NOTINITIALIZED 오류로 조용히 실패함).
        """
        _init_com_for_thread()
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
                    self._system_level = 0.6 * self._system_level + 0.4 * rms
                    resampled = _resample_mono(mono, LOOPBACK_SAMPLE_RATE, self.sample_rate)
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
        silence_since = None
        had_speech_since_flush = False

        while not self._stop_event.is_set():
            remaining = next_flush - time.time()
            try:
                kind, block = self._audio_queue.get(timeout=min(0.5, max(0.01, remaining)))
                (mic_blocks if kind == "mic" else loop_blocks).append(block)
            except queue.Empty:
                pass

            now = time.time()
            is_silent = self._mic_level < SILENCE_RMS_THRESHOLD and (
                not self.include_system_audio or self._system_level < SILENCE_RMS_THRESHOLD
            )
            if is_silent:
                if silence_since is None:
                    silence_since = now
            else:
                silence_since = None
                had_speech_since_flush = True

            elapsed_since_chunk_start = now - (self.chunk_started_at or now)
            should_flush_early = (
                elapsed_since_chunk_start >= MIN_CHUNK_SECONDS
                and silence_since is not None
                and (now - silence_since) >= SILENCE_HOLD_SECONDS
            )

            if now >= next_flush or should_flush_early:
                # 이번 구간에 말소리가 한 번도 없었으면(계속 무음) 화자분리/전사를
                # 돌릴 필요가 없다 — 조용한 시간에도 매번 파이프라인이 도는 낭비를 막는다.
                if (mic_blocks or loop_blocks) and had_speech_since_flush:
                    self._flush_chunk(mic_blocks, loop_blocks)
                mic_blocks, loop_blocks = [], []
                next_flush = now + self.chunk_seconds
                self.chunk_started_at = now
                silence_since = None
                had_speech_since_flush = False

        # 종료 시 큐에 남은 조각까지 마저 처리
        while True:
            try:
                kind, block = self._audio_queue.get_nowait()
                (mic_blocks if kind == "mic" else loop_blocks).append(block)
            except queue.Empty:
                break
        if mic_blocks or loop_blocks:
            # 종료 직전 마지막 조각은 1초가 안 되더라도(예: 마지막 발화 직후 바로
            # 정지) 버리지 않고 처리한다. 평소(min_duration=1.0)에는 짧은 잡음
            # 구간까지 매번 화자분리를 돌리는 낭비를 막기 위해 걸러내지만, 여기서는
            # 마지막 발화를 잃지 않는 것이 더 중요하다.
            self._flush_chunk(mic_blocks, loop_blocks, min_duration=0.2)

    def _flush_chunk(self, mic_blocks, loop_blocks, min_duration=1.0):
        mic_audio = np.concatenate(mic_blocks).astype(np.float32) if mic_blocks else np.zeros(0, dtype=np.float32)
        loop_audio = np.concatenate(loop_blocks).astype(np.float32) if loop_blocks else np.zeros(0, dtype=np.float32)

        length = max(len(mic_audio), len(loop_audio))
        if length == 0:
            return
        duration = length / self.sample_rate
        if duration < min_duration:
            return

        try:
            if self.include_system_audio:
                # 화상회의 모드: 마이크와 시스템 사운드를 섞지 않고 각각 화자분리한다.
                # 섞어서 diarize하면 목소리 톤만으로 다시 구분해야 해서 부정확하다.
                # 마이크를 "항상 나 한 명"으로 고정했었는데, 헤드셋 없이 스피커로
                # 재생하면 상대방 목소리가 마이크에도 그대로 들어와서(음향 누설)
                # 실제로는 여러 명인데 전부 한 사람으로 묶이는 문제가 있었다. 그래서
                # 마이크도 시스템 사운드와 똑같이 화자분리한다 — 실제로 한 명뿐이면
                # 자연히 화자 1명으로 수렴하고, 여러 목소리가 섞여 있으면 나뉜다.
                mic_lines, self._prev_mic_tail = self._diarize_stream(mic_audio, self._prev_mic_tail, "mic")
                loop_lines, self._prev_loop_tail = self._diarize_stream(loop_audio, self._prev_loop_tail, "loop")
                chunk_lines = sorted(mic_lines + loop_lines, key=lambda l: l[0])
            else:
                # 마이크 하나로 여러 사람이 함께 있는 대면 회의: 화자분리가 필요하다.
                combined = np.clip(_pad_to_length(mic_audio, length) + _pad_to_length(loop_audio, length), -1.0, 1.0)
                chunk_lines, self._prev_single_tail = self._diarize_stream(combined, self._prev_single_tail, "mixed")

            self._all_transcript_lines.extend(chunk_lines)
            self._elapsed_offset += duration

            if chunk_lines:
                self._maybe_refresh_summary_async()

            if self.on_chunk_processed:
                self.on_chunk_processed(chunk_lines, list(self._all_transcript_lines), None)
        except Exception as e:
            if self.on_error:
                self.on_error(str(e))

    def _prepare_overlapped_chunk(self, audio, prev_tail):
        """이전 청크의 마지막 overlap_seconds를 이번 청크 앞에 붙여서 모델에 더 넓은
        문맥을 준다 (문장이 청크 경계에서 잘려 잘못 인식되는 것을 줄이기 위함).
        반환: (모델에 넣을 오디오, 붙인 겹침 구간의 길이(초), 다음 청크를 위해 남겨둘 tail)"""
        overlap_samples = int(self._overlap_seconds * self.sample_rate)
        overlap_duration = len(prev_tail) / self.sample_rate
        combined_audio = np.concatenate([prev_tail, audio]) if len(prev_tail) else audio
        new_tail = audio[-overlap_samples:] if len(audio) > overlap_samples else audio.copy()
        return combined_audio, overlap_duration, new_tail

    def _diarize_stream(self, audio, prev_tail, stream_name):
        """오디오 한 스트림에 화자분리+전사를 수행한다. 반환: (lines, 다음 tail)."""
        combined_audio, overlap_duration, new_tail = self._prepare_overlapped_chunk(audio, prev_tail)
        tmp_path = os.path.join(tempfile.gettempdir(), f"live_chunk_{stream_name}_{int(time.time() * 1000)}.wav")
        sf.write(tmp_path, combined_audio, self.sample_rate)
        try:
            boundary = self._elapsed_offset
            raw_lines = process_audio_chunk(
                tmp_path,
                self._registry,
                time_offset=boundary - overlap_duration,
                num_speakers=self.num_speakers,
                hint_terms=self.hint_terms,
            )
            # 겹친 구간 안에서 완전히 끝나는 줄은 이전 청크에서 이미 냈으므로 제외한다.
            lines = [l for l in raw_lines if l[1] > boundary]
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return lines, new_tail

    def _maybe_refresh_summary_async(self):
        """전체 회의록 재생성(LLM 호출)은 청크 처리(화자분리+전사)보다 훨씬 오래
        걸릴 수 있어서, 워커 스레드에서 그대로 돌리면 다음 오디오 청크 처리가
        그만큼 밀려 회의가 길어질수록 실시간 전사가 점점 늦게 표시되는 문제가
        있었다. 별도 스레드에서 돌리고, 이전 생성이 끝나기 전에는 새로 시작하지
        않아(최신 요청 하나만 유지) 워커 스레드와 LLM 호출 시간을 분리한다."""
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
                pass  # 요약 갱신 실패는 무시하고 전사만 계속 진행
            finally:
                with self._summary_lock:
                    self._summary_generating = False

        threading.Thread(target=worker, daemon=True).start()

    def stop(self):
        self._stop_event.set()
        if self._mic_stream:
            self._mic_stream.stop()
            self._mic_stream.close()
        self._loopback_stop.set()
        if self._loopback_thread:
            self._loopback_thread.join(timeout=5)
        if self._worker_thread:
            self._worker_thread.join(timeout=self.chunk_seconds + 30)

        # 녹음 중에는 응답성을 위해 요약을 비동기로 갱신하므로, 정지 시점의
        # self._latest_minutes는 마지막 몇 초 분량이 반영 안 됐을 수 있다.
        # 이제 녹음이 끝났으니(더 이상 실시간성이 중요하지 않으므로) 전체
        # 전사 기준으로 한 번 더 동기적으로 생성해 최종 결과를 최신 상태로 맞춘다.
        if self._all_transcript_lines and llm_configured():
            try:
                full_prompt = build_rolling_prompt(self._all_transcript_lines, self._latest_minutes)
                self._latest_minutes = generate_minutes(full_prompt)
            except Exception:
                pass  # 실패해도 마지막 청크에서 받은 값(있다면)을 그대로 사용

        return self.build_result()

    def build_result(self):
        transcript_text = format_transcript_text(self._all_transcript_lines)
        prompt = build_prompt(transcript_text)
        pitch_by_label = self._registry.pitch_summary()
        display_names = {name: name for name in pitch_by_label}
        return {
            "display_names": display_names,
            "pitch_by_label": pitch_by_label,
            "transcript_lines": list(self._all_transcript_lines),
            "transcript_text": transcript_text,
            "prompt": prompt,
            "minutes": self._latest_minutes,
        }


# ----------------------------------------------------------------------
# 회의록 내보내기 (PPT / PDF)
# ----------------------------------------------------------------------


def parse_minutes_sections(minutes_text):
    """'## 제목' 마크다운 형식의 회의록 텍스트를 (제목, 본문) 리스트로 분리."""
    sections = []
    current_title, current_lines = None, []
    for line in minutes_text.splitlines():
        if line.strip().startswith("## "):
            if current_title is not None:
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line.strip()[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_title is not None:
        sections.append((current_title, "\n".join(current_lines).strip()))
    if not sections:
        sections = [("회의록", minutes_text.strip())]
    return sections


DEFAULT_PPTX_TEMPLATE = os.path.join(os.path.dirname(__file__), "..", "양식_회의록 R01 (190704).pptx")
_DEFAULT_TEMPLATE_LABELS = {"목적", "일시", "참석자", "회의내용"}

PPTX_FONT_NAME = "맑은 고딕"
PPTX_BODY_SIZE_PT = 10
PPTX_TITLE_SIZE_PT = 18

A4_LANDSCAPE_WIDTH = Mm(297)
A4_LANDSCAPE_HEIGHT = Mm(210)


def _find_table_shape(slide):
    for shape in slide.shapes:
        if shape.has_table:
            return shape.table
    return None


def _set_font(font, name=PPTX_FONT_NAME, size_pt=None):
    """python-pptx의 Font.name은 라틴 문자 typeface(a:latin)만 설정한다. 한글이
    실제로 지정한 폰트로 렌더링되려면 동아시아 문자 typeface(a:ea)도 함께 지정해야
    하는데(파워포인트는 스크립트별로 다른 폰트를 쓸 수 있게 되어 있음), python-pptx는
    이 속성에 대한 API를 제공하지 않아 XML을 직접 조작한다."""
    font.name = name
    if size_pt is not None:
        font.size = Pt(size_pt)

    rPr = font._rPr
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        latin = rPr.find(qn("a:latin"))
        if latin is not None:
            latin.addnext(ea)
        else:
            rPr.insert(0, ea)
    ea.set("typeface", name)


def _apply_text_frame_font(text_frame, size_pt, name=PPTX_FONT_NAME):
    for paragraph in text_frame.paragraphs:
        _set_font(paragraph.font, name=name, size_pt=size_pt)
        for run in paragraph.runs:
            _set_font(run.font, name=name, size_pt=size_pt)


def _set_cell_text(cell, text, size_pt=PPTX_BODY_SIZE_PT):
    cell.text = text
    _apply_text_frame_font(cell.text_frame, size_pt)


def _resize_slide_to_a4_landscape(prs):
    """기본 회의록 템플릿(양식_회의록 R01)이 A4가 아니라 예전 파워포인트 4:3
    크기(10x7.5인치)로 되어 있어서, 인쇄 시 용지 비율이 안 맞고 본문 내용이 길면
    슬라이드 경계를 벗어나 보이는 원인 중 하나였다. 슬라이드를 A4 가로(297x210mm)로
    바꾸고, 안에 있는 도형(표/제목/로고)들도 같은 비율로 다시 배치해서 레이아웃
    비율이 유지되게 한다."""
    old_width, old_height = prs.slide_width, prs.slide_height
    if old_width == A4_LANDSCAPE_WIDTH and old_height == A4_LANDSCAPE_HEIGHT:
        return
    width_scale = A4_LANDSCAPE_WIDTH / old_width
    height_scale = A4_LANDSCAPE_HEIGHT / old_height

    for slide in prs.slides:
        for shape in slide.shapes:
            shape.left = int(round(shape.left * width_scale))
            shape.top = int(round(shape.top * height_scale))
            shape.width = int(round(shape.width * width_scale))
            shape.height = int(round(shape.height * height_scale))

    prs.slide_width = A4_LANDSCAPE_WIDTH
    prs.slide_height = A4_LANDSCAPE_HEIGHT


def _is_default_minutes_template(prs):
    """업로드/기본 템플릿이 회사 표준 회의록 양식(R01)과 같은 구조인지 확인.
    (표 안에 목적/일시/참석자/회의내용 라벨이 그대로 있는지로 판별)
    """
    if len(prs.slides) == 0:
        return False
    table = _find_table_shape(prs.slides[0])
    if table is None:
        return False
    labels = {cell.text.strip() for row in table.rows for cell in row.cells}
    return _DEFAULT_TEMPLATE_LABELS.issubset(labels)


def _fill_default_minutes_template(prs, minutes_text, attendees, meeting_date):
    slide = prs.slides[0]
    table = _find_table_shape(slide)
    meeting_date = meeting_date or datetime.now().strftime("%Y-%m-%d")

    sections = dict(parse_minutes_sections(minutes_text))
    purpose = sections.get("회의 요약", "").strip() or "-"

    body_parts = []
    for title in ("안건별 정리", "결정사항", "액션아이템"):
        if sections.get(title, "").strip():
            body_parts.append(f"[{title}]\n{sections[title].strip()}")
    body = "\n\n".join(body_parts) if body_parts else minutes_text.strip() or "-"

    # 표 구조(양식_회의록 R01): [행,열] = 목적(0,0)/일시(1,0)/장소(1,2)/주관부서(1,4)/참석자(2,0)/회의내용(3,0)
    # 각 라벨 오른쪽(병합된) 셀에 실제 값을 채운다.
    _set_cell_text(table.cell(0, 1), purpose)
    _set_cell_text(table.cell(1, 1), meeting_date)
    _set_cell_text(table.cell(1, 3), "-")
    _set_cell_text(table.cell(1, 5), "-")
    _set_cell_text(table.cell(2, 1), ", ".join(attendees) if attendees else "-")
    _set_cell_text(table.cell(3, 1), body)

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        text = shape.text_frame.text.strip()
        if "제목" in text and "[회의록]" in text:
            shape.text_frame.text = f"[회의록] {meeting_date}"
            _apply_text_frame_font(shape.text_frame, PPTX_TITLE_SIZE_PT)
        elif "작성일" in text:
            shape.text_frame.text = f"▷작성일: {meeting_date}"
            _apply_text_frame_font(shape.text_frame, PPTX_BODY_SIZE_PT)


def _fill_default_minutes_template_from_fields(prs, fields):
    """미리보기/수정 탭의 구조화 입력폼 값(목적/일시/장소/참석자/회의내용)을 그대로 표에 채운다.
    minutes_text를 다시 파싱하지 않아서 화면에 보이는 것과 100% 동일하게 나온다."""
    slide = prs.slides[0]
    table = _find_table_shape(slide)
    date = (fields.get("date") or "").strip() or datetime.now().strftime("%Y-%m-%d")

    _set_cell_text(table.cell(0, 1), (fields.get("purpose") or "").strip() or "-")
    _set_cell_text(table.cell(1, 1), date)
    _set_cell_text(table.cell(1, 3), (fields.get("location") or "").strip() or "-")
    _set_cell_text(table.cell(1, 5), (fields.get("department") or "").strip() or "-")
    _set_cell_text(table.cell(2, 1), (fields.get("attendees") or "").strip() or "-")
    _set_cell_text(table.cell(3, 1), (fields.get("content") or "").strip() or "-")

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        text = shape.text_frame.text.strip()
        if "제목" in text and "[회의록]" in text:
            shape.text_frame.text = f"[회의록] {date}"
            _apply_text_frame_font(shape.text_frame, PPTX_TITLE_SIZE_PT)
        elif "작성일" in text:
            shape.text_frame.text = f"▷작성일: {date}"
            _apply_text_frame_font(shape.text_frame, PPTX_BODY_SIZE_PT)


def export_to_pptx(minutes_text, out_path, template_path=None, attendees=None, meeting_date=None, fields=None):
    """
    template_path가 주어지면 그 PPT 파일의 서식(디자인/레이아웃)을 그대로 사용하고,
    없으면(포맷 지정이 없으면) 회사 표준 회의록 양식(양식_회의록 R01)을 기본값으로 사용한다.
    그 양식(또는 같은 구조의 다른 템플릿)이면 표의 목적/일시/참석자/회의내용 칸에
    직접 채워 넣고, 구조가 다른 임의의 커스텀 템플릿이면 기존 방식대로 슬라이드를 새로 만든다.
    fields가 주어지면(미리보기/수정 탭의 구조화 입력폼 값) minutes_text 재파싱 없이 그대로 사용한다.
    """
    if not template_path and os.path.exists(DEFAULT_PPTX_TEMPLATE):
        template_path = DEFAULT_PPTX_TEMPLATE

    prs = Presentation(template_path) if template_path else Presentation()

    if template_path and _is_default_minutes_template(prs):
        _resize_slide_to_a4_landscape(prs)
        if fields:
            _fill_default_minutes_template_from_fields(prs, fields)
        else:
            _fill_default_minutes_template(prs, minutes_text, attendees or [], meeting_date)
        prs.save(out_path)
        return

    title_layout = prs.slide_layouts[0]
    title_slide = prs.slides.add_slide(title_layout)
    if title_slide.shapes.title:
        title_slide.shapes.title.text = "회의록"
    if len(title_slide.placeholders) > 1:
        title_slide.placeholders[1].text = meeting_date or datetime.now().strftime("%Y-%m-%d")

    body_layout_index = 1 if len(prs.slide_layouts) > 1 else 0
    body_layout = prs.slide_layouts[body_layout_index]

    for title, body in parse_minutes_sections(minutes_text):
        slide = prs.slides.add_slide(body_layout)
        if slide.shapes.title:
            slide.shapes.title.text = title

        body_placeholder = None
        for ph in slide.placeholders:
            if ph.placeholder_format.idx != 0:
                body_placeholder = ph
                break

        if body_placeholder is not None:
            lines = [l.strip("-• ").strip() for l in body.splitlines() if l.strip()] or ["(내용 없음)"]
            tf = body_placeholder.text_frame
            tf.text = lines[0]
            for line in lines[1:]:
                p = tf.add_paragraph()
                p.text = line

    prs.save(out_path)


_KOREAN_FONT_NAME = None


def _register_korean_font():
    global _KOREAN_FONT_NAME
    if _KOREAN_FONT_NAME:
        return _KOREAN_FONT_NAME

    candidates = [
        (r"C:\Windows\Fonts\malgun.ttf", "MalgunGothic"),
        (r"C:\Windows\Fonts\malgunbd.ttf", "MalgunGothicBold"),
    ]
    for path, name in candidates:
        if os.path.exists(path):
            pdfmetrics.registerFont(TTFont(name, path))
            _KOREAN_FONT_NAME = name
            return name

    _KOREAN_FONT_NAME = "Helvetica"  # 한글 폰트를 못 찾으면 최후 수단 (한글 미표시 위험)
    return _KOREAN_FONT_NAME


def _escape_for_pdf(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def export_to_pdf(minutes_text, out_path, fields=None):
    """fields가 주어지면(미리보기/수정 탭의 구조화 입력폼 값) 그 필드 순서(목적/일시/장소/
    주관부서-작성자/참석자/회의내용)대로 렌더링해서 화면 미리보기와 동일하게 만든다."""
    font_name = _register_korean_font()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("KTitle", parent=styles["Title"], fontName=font_name, fontSize=20)
    heading_style = ParagraphStyle(
        "KHeading", parent=styles["Heading2"], fontName=font_name, fontSize=14, spaceBefore=14, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "KBody", parent=styles["BodyText"], fontName=font_name, fontSize=10.5, leading=15
    )

    doc = SimpleDocTemplate(
        out_path, pagesize=A4, topMargin=20 * mm, bottomMargin=20 * mm, leftMargin=20 * mm, rightMargin=20 * mm
    )
    story = [Paragraph("회의록", title_style), Spacer(1, 8 * mm)]

    if fields:
        date = (fields.get("date") or "").strip() or datetime.now().strftime("%Y-%m-%d")
        sections = [
            ("목적", fields.get("purpose") or "-"),
            ("일시", date),
            ("장소", fields.get("location") or "-"),
            ("주관부서/작성자", fields.get("department") or "-"),
            ("참석자", fields.get("attendees") or "-"),
            ("회의내용", fields.get("content") or "-"),
        ]
    else:
        sections = parse_minutes_sections(minutes_text)

    for title, body in sections:
        story.append(Paragraph(_escape_for_pdf(title), heading_style))
        body_lines = [l.strip() for l in body.splitlines() if l.strip()] or ["(내용 없음)"]
        for line in body_lines:
            story.append(Paragraph(_escape_for_pdf(line), body_style))
        story.append(Spacer(1, 4 * mm))

    doc.build(story)
