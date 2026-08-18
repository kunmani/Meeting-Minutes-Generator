from pyannote.audio import Pipeline

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")

output = pipeline("../녹음 (2).wav")

for turn, _, speaker in output.speaker_diarization.itertracks(yield_label=True):
    print(f"[{turn.start:.2f}s -> {turn.end:.2f}s] {speaker}")
