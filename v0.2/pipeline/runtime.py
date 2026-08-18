"""FFmpeg/CUDA DLL 경로 등록과 Hugging Face 오프라인 정책.

pyannote/faster-whisper를 import하기 전에 이 모듈이 먼저 로드되어야 한다.
"""

import os

_FFMPEG_BIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ffmpeg_bin")
_FFMPEG_BIN_DIR = os.path.normpath(_FFMPEG_BIN_DIR)


def _register_dll_dir(path):
    if not path or not os.path.isdir(path):
        return
    os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(path)
        except OSError:
            pass


if os.path.isdir(_FFMPEG_BIN_DIR):
    _register_dll_dir(_FFMPEG_BIN_DIR)

# faster-whisper(ctranslate2) GPU 추론용 cuBLAS/cuDNN DLL (pip nvidia-* 패키지)
for _nvidia_pkg in ("nvidia.cublas", "nvidia.cudnn"):
    try:
        _mod = __import__(_nvidia_pkg, fromlist=["_"])
        _pkg_dir = next(iter(_mod.__path__), None)
        if _pkg_dir:
            _register_dll_dir(os.path.join(_pkg_dir, "bin"))
    except ImportError:
        pass

os.environ.setdefault("OLLAMA_MODEL", "qwen3:8b")
os.environ.setdefault("OLLAMA_HOST", "http://localhost:11434")

PYANNOTE_DIARIZE_REPO = "pyannote/speaker-diarization-3.1"


def huggingface_hub_dir():
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(hf_home, "hub")


def pyannote_cache_present():
    """게이트 모델이 로컬 캐시에 있는지 대략적으로 확인한다."""
    marker = "models--" + PYANNOTE_DIARIZE_REPO.replace("/", "--")
    path = os.path.join(huggingface_hub_dir(), marker)
    return os.path.isdir(path)


def apply_hf_offline_policy():
    """캐시가 있으면 기본으로 오프라인 모드를 켠다.

    모델을 새로 받으려면 ALLOW_HF_DOWNLOAD=1 (download_model.py가 설정함).
    이미 HF_HUB_OFFLINE이 환경에 있으면 그 값을 존중한다.
    """
    if os.environ.get("ALLOW_HF_DOWNLOAD", "").strip().lower() in ("1", "true", "yes"):
        os.environ.pop("HF_HUB_OFFLINE", None)
        return {"offline": False, "cache_present": pyannote_cache_present(), "policy": "allow_download"}

    cache_present = pyannote_cache_present()
    if "HF_HUB_OFFLINE" not in os.environ and cache_present:
        os.environ["HF_HUB_OFFLINE"] = "1"

    offline = os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "yes")
    return {"offline": offline, "cache_present": cache_present, "policy": "auto"}


def check_runtime():
    hf = apply_hf_offline_policy()
    warnings = []
    if not hf["cache_present"]:
        warnings.append(
            "pyannote 모델 캐시가 없습니다. 인터넷이 되는 PC에서 download_model.py를 실행한 뒤 캐시를 반입하세요."
        )
    return {
        "ffmpeg_bin": os.path.isdir(_FFMPEG_BIN_DIR),
        "ffmpeg_bin_dir": _FFMPEG_BIN_DIR if os.path.isdir(_FFMPEG_BIN_DIR) else None,
        "hf_offline": hf["offline"],
        "hf_cache_present": hf["cache_present"],
        "hf_policy": hf["policy"],
        "warning": " ".join(warnings) if warnings else None,
    }


apply_hf_offline_policy()
