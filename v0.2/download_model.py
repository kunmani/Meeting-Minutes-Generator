import os

# 모델 반입용 스크립트이므로 오프라인 정책을 잠시 해제한다.
os.environ["ALLOW_HF_DOWNLOAD"] = "1"
os.environ.pop("HF_HUB_OFFLINE", None)

from huggingface_hub import login
from pyannote.audio import Pipeline

login(token=os.environ["HF_TOKEN"])
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")
print("다운로드 완료!")
