import numpy as np
from pyannote.audio import Audio

from .constants import (
    GENDER_PITCH_FEMALE_MIN_HZ,
    GENDER_PITCH_MALE_MAX_HZ,
    GENDER_RELATIVE_HIGHER_MIN_HZ,
    GENDER_RELATIVE_LOWER_MAX_HZ,
    GENDER_RELATIVE_MIN_GAP_HZ,
)
from .models import get_embedding_inference


def stabilize_f0(freqs, fmin=65.0, fmax=400.0):
    """유성음 F0 표본에서 옥타브 점프(2배음)를 접어 대표 피치를 구한다.

    남성이 ~100Hz인데 pyin이 198Hz처럼 2배로 잡는 경우가 있어, 낮은 쪽 봉우리
    근처의 2배 값들을 반으로 접는다. 높은 여성(250Hz대)처럼 낮은 봉우리가 없으면
    중앙값을 그대로 쓴다.
    """
    values = np.asarray(freqs, dtype=np.float64)
    values = values[np.isfinite(values)]
    values = values[(values >= fmin) & (values <= fmax)]
    if values.size == 0:
        return None

    folded = values.copy()
    for _ in range(4):
        low = float(np.percentile(folded, 25))
        if low < fmin:
            break
        near_double = (folded >= low * 1.8) & (folded <= low * 2.25)
        if np.count_nonzero(near_double) >= max(3, int(0.08 * folded.size)):
            folded = np.where(near_double, folded / 2.0, folded)
            continue
        break
    return float(np.median(folded))


def gender_from_absolute_pitch(pitch):
    """한 화자만 있을 때 쓰는 보수적 판정. 애매하면 '화자'."""
    if pitch is None:
        return "화자"
    if pitch < GENDER_PITCH_MALE_MAX_HZ:
        return "남자"
    if pitch > GENDER_PITCH_FEMALE_MIN_HZ:
        return "여자"
    return "화자"


def assign_gender_labels(pitch_by_label, ordered_labels):
    """화자별 남자/여자/화자 라벨. 피치 차이가 충분하면 상대 비교를 우선한다."""
    valid = {label: pitch_by_label.get(label) for label in ordered_labels if pitch_by_label.get(label) is not None}
    genders = {}
    if len(valid) >= 2:
        low_label = min(valid, key=valid.get)
        high_label = max(valid, key=valid.get)
        low_pitch, high_pitch = valid[low_label], valid[high_label]
        if (
            high_pitch - low_pitch >= GENDER_RELATIVE_MIN_GAP_HZ
            and low_pitch <= GENDER_RELATIVE_LOWER_MAX_HZ
            and high_pitch >= GENDER_RELATIVE_HIGHER_MIN_HZ
        ):
            midpoint = (low_pitch + high_pitch) / 2.0
            for label, pitch in valid.items():
                genders[label] = "남자" if pitch <= midpoint else "여자"

    for label in ordered_labels:
        if label not in genders:
            genders[label] = gender_from_absolute_pitch(pitch_by_label.get(label))
    return genders


def estimate_speaker_pitch(diarization, audio_file, progress_cb=None):
    """화자별 발화 구간을 모아 평균 피치(F0)를 추정한다."""
    if progress_cb:
        progress_cb("화자 목소리 특성(피치) 분석 중...")

    import librosa

    audio_loader = Audio(sample_rate=16000, mono=True)
    labels = sorted({spk for _, _, spk in diarization.itertracks(yield_label=True)})

    pitch_by_label = {}
    for label in labels:
        freqs = []
        collected = 0.0
        for turn, _, spk in diarization.itertracks(yield_label=True):
            if spk != label or turn.duration < 0.3:
                continue
            if collected >= 45.0:
                break
            waveform, sr = audio_loader.crop(audio_file, turn, mode="pad")
            y = waveform.numpy()[0]
            f0, _, _ = librosa.pyin(y, fmin=65, fmax=400, sr=sr)
            f0 = f0[~np.isnan(f0)]
            freqs.extend(f0.tolist())
            collected += float(turn.duration)
        pitch_by_label[label] = stabilize_f0(freqs)

    return pitch_by_label


def build_speaker_display_names(diarization, pitch_by_label):
    """SPEAKER_00 등의 임시 레이블을 등장 순서 기준 남자1/여자1/화자1 형식으로 변환."""
    first_appearance = {}
    for turn, _, spk in diarization.itertracks(yield_label=True):
        if spk not in first_appearance or turn.start < first_appearance[spk]:
            first_appearance[spk] = turn.start

    ordered_labels = sorted(first_appearance, key=lambda l: first_appearance[l])
    genders = assign_gender_labels(pitch_by_label, ordered_labels)

    gender_counts = {"남자": 0, "여자": 0, "화자": 0}
    display_names = {}
    for label in ordered_labels:
        gender = genders[label]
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
    lines = []
    for seg in segments:
        mid = (seg.start + seg.end) / 2
        label = speaker_at(diarization, mid)
        display = display_names.get(label, label)
        lines.append((seg.start, seg.end, display, seg.text.strip()))
    return lines


def estimate_speaker_embeddings(diarization, audio_file):
    inference = get_embedding_inference()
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
    """청크 간 화자 동일성을 유지하는 레지스트리."""

    def __init__(self, match_tolerance_hz=35, embedding_similarity_threshold=0.75):
        self.match_tolerance_hz = match_tolerance_hz
        self.embedding_similarity_threshold = embedding_similarity_threshold
        self._entries = []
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
                {
                    "name": name,
                    "gender": "화자",
                    "pitches": [],
                    "embeddings": [embedding] if embedding is not None else [],
                }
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

        gender = gender_from_absolute_pitch(pitch)
        self._gender_counts[gender] += 1
        name = f"{gender}{self._gender_counts[gender]}"
        self._entries.append(
            {
                "name": name,
                "gender": gender,
                "pitches": [pitch],
                "embeddings": [embedding] if embedding is not None else [],
            }
        )
        return name

    def pitch_summary(self):
        return {
            e["name"]: (sum(e["pitches"]) / len(e["pitches"]) if e["pitches"] else None) for e in self._entries
        }
