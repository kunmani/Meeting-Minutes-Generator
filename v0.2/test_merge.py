from pyannote.audio import Pipeline
from faster_whisper import WhisperModel

diarize_pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
diarization = diarize_pipeline("../녹음.wav").speaker_diarization

whisper_model = WhisperModel("medium", device="cpu", compute_type="int8")
segments, info = whisper_model.transcribe("../녹음.wav", beam_size=5)

def speaker_at(t):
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

for seg in segments:
    mid = (seg.start + seg.end) / 2
    speaker = speaker_at(mid)
    print(f"[{seg.start:.2f}s -> {seg.end:.2f}s] {speaker}: {seg.text.strip()}")
