import re

from .constants import (
    LIVE_STT_BEAM_SIZE,
    STT_HALLUCINATION_EXACT,
    STT_HALLUCINATION_PHRASES,
    STT_PREVIOUS_LINE_COUNT,
    STT_PROMPT_MAX_CHARS,
)
from .minutes import build_prompt, format_transcript_text, generate_minutes, llm_configured
from .models import get_diarize_pipeline, get_whisper_model, prepare_whisper_for_batch
from .speakers import (
    build_speaker_display_names,
    build_transcript_lines,
    estimate_speaker_embeddings,
    estimate_speaker_pitch,
)

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[.。．!?！？~…,，·\"'“”‘’`]+")


def _normalize_stt_text(text):
    compact = _WS_RE.sub("", (text or "").strip())
    return _PUNCT_RE.sub("", compact)


def is_stt_hallucination(text):
    """짧은 청크/무음에서 Whisper가 자주 지어내는 문구인지 본다."""
    compact = _normalize_stt_text(text)
    if not compact:
        return True
    for phrase in STT_HALLUCINATION_EXACT:
        if compact == _normalize_stt_text(phrase):
            return True
    for phrase in STT_HALLUCINATION_PHRASES:
        needle = _normalize_stt_text(phrase)
        if not needle:
            continue
        if needle in compact or compact in needle:
            return True
    return False


def is_unreliable_stt_segment(seg):
    """무음인데 단어를 지어낸 구간을 걸러낸다."""
    no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
    if no_speech >= 0.55:
        return True
    avg_lp = getattr(seg, "avg_logprob", None)
    if avg_lp is not None and float(avg_lp) < -1.15:
        return True
    return False


def recent_transcript_context(transcript_lines, max_lines=STT_PREVIOUS_LINE_COUNT):
    """직전 발화 중 환각이 아닌 텍스트만 짧게 이어 붙인다."""
    texts = []
    for row in transcript_lines or []:
        text = row[3].strip() if len(row) > 3 else ""
        if text and not is_stt_hallucination(text):
            texts.append(text)
    return " ".join(texts[-max_lines:])


def build_whisper_initial_prompt(hint_terms=None, previous_lines=None):
    """용어 힌트와 직전 대사만 넣는다. 지시문을 넣으면 그 문장을 읽어버리는 경우가 있다.

    내용이 없으면 None을 반환해 Whisper가 빈 프롬프트를 따라 말하지 않게 한다.
    """
    parts = []
    hints = (hint_terms or "").strip()
    if hints:
        parts.append(hints.replace(",", " "))
    previous = recent_transcript_context(previous_lines)
    if previous:
        parts.append(previous)

    prompt = " ".join(parts).strip()
    if not prompt:
        return None
    if len(prompt) > STT_PROMPT_MAX_CHARS:
        return prompt[:STT_PROMPT_MAX_CHARS].rstrip()
    return prompt


def _transcribe_audio(
    whisper_model,
    audio_file,
    hint_terms=None,
    previous_lines=None,
    condition_on_previous_text=True,
    vad_filter=True,
    beam_size=5,
):
    prompt = build_whisper_initial_prompt(hint_terms, previous_lines)
    kwargs = {
        "beam_size": beam_size,
        "language": "ko",
        "vad_filter": vad_filter,
        "condition_on_previous_text": condition_on_previous_text,
    }
    if vad_filter:
        kwargs["vad_parameters"] = {
            "threshold": 0.35,
            "min_silence_duration_ms": 400,
            "speech_pad_ms": 250,
        }
    if prompt:
        kwargs["initial_prompt"] = prompt
    return whisper_model.transcribe(audio_file, **kwargs)


def diarize_and_transcribe(audio_file, progress_cb=None, num_speakers=None, hint_terms=None):
    if progress_cb:
        progress_cb("화자분리 모델 로드 중...")
    diarize_pipeline = get_diarize_pipeline()

    if progress_cb:
        progress_cb("화자분리 진행 중...")
    diarize_kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    diarization = diarize_pipeline(audio_file, **diarize_kwargs).speaker_diarization

    if progress_cb:
        progress_cb("음성인식(STT) 모델 로드 중...")
    whisper_model = get_whisper_model()

    if progress_cb:
        progress_cb("음성인식(STT) 진행 중...")
    segments, _ = _transcribe_audio(whisper_model, audio_file, hint_terms=hint_terms)
    segments = [
        s for s in segments if s.text.strip() and not is_stt_hallucination(s.text) and not is_unreliable_stt_segment(s)
    ]

    return diarization, segments


def process_audio_file(audio_file, progress_cb=None, num_speakers=None, hint_terms=None):
    if progress_cb:
        progress_cb("배치용 Whisper 준비 중 (CPU에서는 긴 녹음일수록 시간이 걸립니다)...")
    prepare_whisper_for_batch()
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
        "diarized": True,
    }


def transcribe_live_chunk(
    chunk_file,
    speaker_name="화자1",
    time_offset=0.0,
    hint_terms=None,
    previous_lines=None,
    drop_unreliable=False,
):
    """실시간용: 화자분리 없이 Whisper만 돌린다."""
    whisper_model = get_whisper_model()
    segments, _ = _transcribe_audio(
        whisper_model,
        chunk_file,
        hint_terms=hint_terms,
        previous_lines=None,
        condition_on_previous_text=False,
        vad_filter=False,
        beam_size=LIVE_STT_BEAM_SIZE,
    )
    last_text = ""
    for prev in reversed(previous_lines or []):
        if len(prev) > 3 and prev[3].strip() and not is_stt_hallucination(prev[3]):
            last_text = prev[3].strip()
            break
    lines = []
    for seg in segments:
        text = (seg.text or "").strip()
        if not text or is_stt_hallucination(text):
            continue
        if drop_unreliable and is_unreliable_stt_segment(seg):
            continue
        if text == last_text:
            continue
        lines.append((seg.start + time_offset, seg.end + time_offset, speaker_name, text))
        last_text = text
    return lines


def process_audio_chunk(
    chunk_file,
    registry,
    time_offset=0.0,
    num_speakers=None,
    hint_terms=None,
    previous_lines=None,
    include_embeddings=True,
):
    """짧은 오디오 청크 하나를 화자분리+전사하고, registry로 전역 화자명을 매긴다."""
    diarize_pipeline = get_diarize_pipeline()
    diarize_kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    diarization = diarize_pipeline(chunk_file, **diarize_kwargs).speaker_diarization

    whisper_model = get_whisper_model()
    segments, _ = _transcribe_audio(
        whisper_model,
        chunk_file,
        hint_terms=hint_terms,
        previous_lines=None,
        condition_on_previous_text=False,
    )
    segments = list(segments)

    local_pitch = estimate_speaker_pitch(diarization, chunk_file)
    local_embeddings = (estimate_speaker_embeddings(diarization, chunk_file) or {}) if include_embeddings else {}
    local_to_global = {
        label: registry.resolve(pitch, local_embeddings.get(label)) for label, pitch in local_pitch.items()
    }

    from .speakers import speaker_at

    lines = []
    last_text = ""
    for prev in reversed(previous_lines or []):
        if len(prev) > 3 and prev[3].strip() and not is_stt_hallucination(prev[3]):
            last_text = prev[3].strip()
            break
    for seg in segments:
        text = seg.text.strip()
        if not text or is_stt_hallucination(text) or is_unreliable_stt_segment(seg):
            continue
        if text == last_text:
            continue
        mid = (seg.start + seg.end) / 2
        local_label = speaker_at(diarization, mid)
        global_name = local_to_global.get(local_label, "화자?")
        lines.append((seg.start + time_offset, seg.end + time_offset, global_name, text))
        last_text = text
    return lines
