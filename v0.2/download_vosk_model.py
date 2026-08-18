"""실시간 자막용 Vosk 한국어 소형 모델을 받는다.

인터넷이 되는 PC에서 실행한 뒤, v0.2/models/vosk-model-small-ko-0.22 폴더를 VDI로 복사한다.
"""

import os
import urllib.request
import zipfile

MODEL_NAME = "vosk-model-small-ko-0.22"
URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"
ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
DEST = os.path.join(MODELS_DIR, MODEL_NAME)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    if os.path.isdir(os.path.join(DEST, "am")):
        print(f"이미 있습니다: {DEST}")
        return
    zip_path = os.path.join(MODELS_DIR, MODEL_NAME + ".zip")
    print(f"다운로드 중: {URL}")
    urllib.request.urlretrieve(URL, zip_path)
    print("압축 해제 중...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(MODELS_DIR)
    try:
        os.remove(zip_path)
    except OSError:
        pass
    print(f"완료: {DEST}")


if __name__ == "__main__":
    main()
