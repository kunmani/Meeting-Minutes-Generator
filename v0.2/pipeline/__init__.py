"""회의록 파이프라인 패키지. 공개 API는 v0.1의 pipeline 모듈과 호환된다."""

from . import runtime  # noqa: F401
from .devices import DeviceLevelTester, RecordPlaybackTester, list_audio_devices, pad_to_length
from .export import export_to_pdf, export_to_pptx
from .live import LiveMeetingSession, merge_dual_stream_lines
from .minutes import (
    build_prompt,
    build_rolling_prompt,
    format_transcript_text,
    generate_minutes,
    list_ollama_models,
    llm_configured,
    parse_minutes_sections,
)
from .runtime import check_runtime
from .speakers import SpeakerRegistry, build_speaker_display_names, stabilize_f0
from .transcribe import (
    build_whisper_initial_prompt,
    diarize_and_transcribe,
    is_stt_hallucination,
    process_audio_chunk,
    process_audio_file,
    transcribe_live_chunk,
)

# 기존 테스트/호출부가 쓰던 비공개 이름
_pad_to_length = pad_to_length

__all__ = [
    "DeviceLevelTester",
    "LiveMeetingSession",
    "RecordPlaybackTester",
    "SpeakerRegistry",
    "build_prompt",
    "build_rolling_prompt",
    "build_speaker_display_names",
    "build_whisper_initial_prompt",
    "check_runtime",
    "diarize_and_transcribe",
    "export_to_pdf",
    "export_to_pptx",
    "format_transcript_text",
    "generate_minutes",
    "is_stt_hallucination",
    "list_audio_devices",
    "list_ollama_models",
    "llm_configured",
    "merge_dual_stream_lines",
    "parse_minutes_sections",
    "process_audio_chunk",
    "process_audio_file",
    "transcribe_live_chunk",
    "stabilize_f0",
    "_pad_to_length",
]
