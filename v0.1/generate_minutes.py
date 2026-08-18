import pipeline

AUDIO_FILE = "../녹음.wav"


def main():
    result = pipeline.process_audio_file(AUDIO_FILE, progress_cb=print)

    print("=== 화자 매핑 ===")
    for label, display in result["display_names"].items():
        pitch = result["pitch_by_label"].get(label)
        pitch_str = f"{pitch:.0f}Hz" if pitch else "추정 실패"
        print(f"{label} -> {display} (평균 피치 {pitch_str})")

    print("\n=== 생성된 프롬프트 (EXAONE/Claude 등에 그대로 사용) ===\n")
    print(result["prompt"])

    if result["minutes"]:
        print("\n=== 회의록 (EXAONE 자동 생성) ===\n")
        print(result["minutes"])
    else:
        print(
            "\n[EXAONE_API_URL / EXAONE_API_KEY 환경변수 미설정 — 자동 생성 생략]\n"
            "VDI에서 EXAONE API 정보를 확보하면 위 두 환경변수를 설정해 자동 생성하거나,\n"
            "지금은 위 프롬프트를 claude.ai 등에 직접 붙여넣어 확인하세요."
        )


if __name__ == "__main__":
    main()
