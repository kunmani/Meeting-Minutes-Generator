import os
import threading

from . import runtime  # noqa: F401  — DLL/HF 정책을 import 시점에 적용
from .runtime import PYANNOTE_DIARIZE_REPO

_diarize_pipeline = None
_whisper_model = None
_whisper_cpu_threads = None
_embedding_inference = None
_embedding_unavailable = False
_model_lock = threading.Lock()
_embedding_lock = threading.Lock()


def _whisper_gpu_available():
    """faster-whisper(ctranslate2)가 실제로 쓸 수 있는 GPU가 있는지 확인한다."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def get_diarize_pipeline():
    global _diarize_pipeline
    if _diarize_pipeline is not None:
        return _diarize_pipeline
    with _model_lock:
        if _diarize_pipeline is None:
            from pyannote.audio import Pipeline

            _diarize_pipeline = Pipeline.from_pretrained(PYANNOTE_DIARIZE_REPO)
        return _diarize_pipeline


def _cpu_whisper_threads(batch=False):
    n = os.cpu_count() or 4
    if batch:
        return max(4, min(8, n))
    return 2


def get_whisper_model(batch=False):
    global _whisper_model, _whisper_cpu_threads
    if _whisper_gpu_available():
        if _whisper_model is not None:
            return _whisper_model
        with _model_lock:
            if _whisper_model is None:
                import numpy as np
                from faster_whisper import WhisperModel

                try:
                    candidate = WhisperModel("large-v3", device="cuda", compute_type="float16")
                    # WhisperModel(...) 생성자는 cuBLAS/cuDNN이 없어도 그냥 성공한다 —
                    # 실제 CUDA 커널 로드는 추론을 처음 돌릴 때 지연 발생한다. GPU 장치는
                    # 잡히는데(get_cuda_device_count > 0) DLL이 없거나 깨져 있으면
                    # 아래 "warm-up" 추론에서 실패하는데, 여기서 잡아야 CPU로 안전하게
                    # 대체할 수 있다 (안 그러면 실제 회의 처리 도중에 죽는다).
                    segments, _ = candidate.transcribe(np.zeros(16000, dtype=np.float32), language="ko", beam_size=1)
                    list(segments)
                    _whisper_model = candidate
                    _whisper_cpu_threads = None
                except Exception:
                    _whisper_model = None
            if _whisper_model is not None:
                return _whisper_model

    want = _cpu_whisper_threads(batch)
    if _whisper_model is not None and _whisper_cpu_threads == want:
        return _whisper_model
    with _model_lock:
        if _whisper_model is not None and _whisper_cpu_threads == want:
            return _whisper_model
        from faster_whisper import WhisperModel

        _whisper_model = WhisperModel("medium", device="cpu", compute_type="int8", cpu_threads=want)
        _whisper_cpu_threads = want
        return _whisper_model


def prepare_whisper_for_batch():
    """종료 후/파일 처리 때는 코어를 더 써서 30분 녹음이 덜 늘어지게 한다."""
    if _whisper_gpu_available():
        return get_whisper_model()
    want = _cpu_whisper_threads(True)
    global _whisper_model, _whisper_cpu_threads
    if _whisper_model is not None and _whisper_cpu_threads == want:
        return _whisper_model
    with _model_lock:
        _whisper_model = None
        _whisper_cpu_threads = None
    import gc

    gc.collect()
    return get_whisper_model(batch=True)


def get_embedding_inference():
    """화자 임베딩 모델을 지연 로드. 실패하면 None (피치 매칭으로 대체)."""
    global _embedding_inference, _embedding_unavailable
    if _embedding_unavailable:
        return None
    if _embedding_inference is not None:
        return _embedding_inference
    with _embedding_lock:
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


def release_diarize_models():
    """실시간 중에는 화자분리 모델만 내려 Whisper와 메모리를 나누지 않게 한다."""
    global _diarize_pipeline, _embedding_inference
    with _model_lock:
        _diarize_pipeline = None
    with _embedding_lock:
        _embedding_inference = None
    import gc

    gc.collect()
    try:
        import torch

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def release_heavy_asr():
    """Whisper까지 포함해 무거운 ASR을 모두 내린다."""
    global _whisper_model, _whisper_cpu_threads
    with _model_lock:
        _whisper_model = None
        _whisper_cpu_threads = None
    release_diarize_models()
