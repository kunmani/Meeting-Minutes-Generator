import os
from huggingface_hub import login
from pyannote.audio import Pipeline

# 환경변수(HF_TOKEN)에 저장해둔 토큰으로 로그인
login(token=os.environ["HF_TOKEN"])

# 모델 다운로드 (처음 실행 시 자동으로 캐시 폴더에 저장됨)
pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1")

print("다운로드 완료!")