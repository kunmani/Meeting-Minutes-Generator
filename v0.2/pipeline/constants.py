# 단일 Hz 컷오프는 남/여가 겹치는 구간에서 오분류가 잦다.
# 절대 판정은 아래 두 경계만 쓰고, 그 사이는 '화자'로 둔다.
GENDER_PITCH_MALE_MAX_HZ = 150
GENDER_PITCH_FEMALE_MIN_HZ = 190
# 화자가 2명 이상이고 피치 차이가 충분하면, 낮은 쪽을 남자·높은 쪽을 여자로 본다.
# (예: 198Hz vs 268Hz — 절대 165Hz 컷이면 둘 다 여자가 됨)
GENDER_RELATIVE_MIN_GAP_HZ = 45
GENDER_RELATIVE_LOWER_MAX_HZ = 210
GENDER_RELATIVE_HIGHER_MIN_HZ = 230

ROLLING_SUMMARY_CHAR_THRESHOLD = 6000
ROLLING_RECENT_LINE_COUNT = 40

LOOPBACK_SAMPLE_RATE = 48000
LOOPBACK_BLOCK_FRAMES = 2048

SILENCE_RMS_THRESHOLD = 0.002
MIN_CHUNK_SECONDS = 2.5
SILENCE_HOLD_SECONDS = 0.6
# 실시간 화면은 짧은 STT만. 화자분리는 녹음 종료 후 전체 파일에 한 번 돌린다.
LIVE_CHUNK_SECONDS = 2.5
LIVE_MIN_CHUNK_SECONDS = 1.0
LIVE_OVERLAP_SECONDS = 0.8
LIVE_STT_BEAM_SIZE = 5
# 청크 전체를 버릴지 판단할 때 쓰는 최소 에너지. 이보다 낮으면 무음으로 보고 Whisper를 안 돌린다.
SPEECH_RMS_MIN = 0.0012

# Whisper initial_prompt는 '이전 대사'처럼 보여야 한다. 지시문은 그대로 읽어버리는 경우가 많다.
STT_PROMPT_MAX_CHARS = 220
STT_PREVIOUS_LINE_COUNT = 2
STT_HALLUCINATION_PHRASES = (
    "시청해주셔서 감사합니다",
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "좋아요와 구독",
    "자막을 제공",
    "자막 제공",
    "다음 영상에서",
    "지금까지 뉴스",
    "고유명사와 숫자는 정확히",
    "한국어 회의 녹음입니다",
    "오신 것을 환영합니다",
    "오신것을 환영합니다",
)
# 문장 전체가 이것뿐일 때만 환각으로 본다. (회의에서 진짜로 말할 수도 있는 짧은 인사)
STT_HALLUCINATION_EXACT = (
    "감사합니다",
    "고맙습니다",
    "감사해요",
    "고마워요",
    "수고하셨습니다",
    "수고하세요",
    "환영합니다",
    "안녕히계세요",
    "아멘",
)
