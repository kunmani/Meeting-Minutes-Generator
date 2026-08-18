import os

import requests

from .constants import ROLLING_RECENT_LINE_COUNT, ROLLING_SUMMARY_CHAR_THRESHOLD

PROMPT_TEMPLATE = """다음은 회의 녹음을 화자분리 + 음성인식(STT)한 결과입니다. 화자 레이블은 실제 이름이 아니라 임시로 붙은 표시이니, 대화 맥락을 보고 자연스럽게 참고만 하세요.

아래 형식으로 회의록을 작성해주세요:

## 회의 요약
(전체 대화를 3~5줄로 요약)

## 안건별 정리
(대화에서 다뤄진 주제/안건별로 나눠서 정리. 안건이 명확하지 않으면 대화 흐름 순서대로 정리)

## 결정사항
(합의되거나 확정된 내용. 없으면 "결정사항 없음"이라고 표시)

## 액션아이템
(담당자 - 할 일 - 기한 형식으로. 담당자/기한이 대화에서 언급 안 됐으면 "미정"으로 표시. 액션아이템이 없으면 "없음"이라고 표시)

---전사 결과---
{transcript}
"""

ROLLING_PROMPT_TEMPLATE = """다음은 진행 중인 회의의 지금까지 요약과, 그 이후 새로 이어진 대화 전사입니다.
아래 회의록 형식을 유지하면서 기존 요약 내용에 새 전사 내용을 자연스럽게 반영해 전체 회의록을 다시 작성해주세요.
화자 레이블은 실제 이름이 아니라 임시로 붙은 표시이니, 대화 맥락을 보고 자연스럽게 참고만 하세요.

아래 형식으로 회의록을 작성해주세요:

## 회의 요약
(전체 대화를 3~5줄로 요약)

## 안건별 정리
(대화에서 다뤄진 주제/안건별로 나눠서 정리. 안건이 명확하지 않으면 대화 흐름 순서대로 정리)

## 결정사항
(합의되거나 확정된 내용. 없으면 "결정사항 없음"이라고 표시)

## 액션아이템
(담당자 - 할 일 - 기한 형식으로. 담당자/기한이 대화에서 언급 안 됐으면 "미정"으로 표시. 액션아이템이 없으면 "없음"이라고 표시)

---지금까지의 요약---
{previous_summary}

---새로 이어진 전사 내용---
{transcript}
"""


def format_transcript_text(transcript_lines):
    return "\n".join(
        f"[{start:.2f}s -> {end:.2f}s] {speaker}: {text}"
        for start, end, speaker, text in transcript_lines
    )


def build_prompt(transcript_text):
    return PROMPT_TEMPLATE.format(transcript=transcript_text)


def build_rolling_prompt(all_lines, previous_summary):
    full_text = format_transcript_text(all_lines)
    if len(full_text) <= ROLLING_SUMMARY_CHAR_THRESHOLD or not previous_summary:
        return build_prompt(full_text)

    recent_text = format_transcript_text(all_lines[-ROLLING_RECENT_LINE_COUNT:])
    return ROLLING_PROMPT_TEMPLATE.format(previous_summary=previous_summary, transcript=recent_text)


def parse_minutes_sections(minutes_text):
    """'## 제목' 마크다운 형식의 회의록 텍스트를 (제목, 본문) 리스트로 분리."""
    sections = []
    current_title, current_lines = None, []
    for line in minutes_text.splitlines():
        if line.strip().startswith("## "):
            if current_title is not None:
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line.strip()[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_title is not None:
        sections.append((current_title, "\n".join(current_lines).strip()))
    if not sections:
        sections = [("회의록", minutes_text.strip())]
    return sections


def exaone_configured():
    return "EXAONE_API_URL" in os.environ and "EXAONE_API_KEY" in os.environ


def call_exaone_api(prompt):
    """
    TODO: 사내 EXAONE API 연동. VDI에서 API 키/엔드포인트 확보 후
    사내 API 문서의 실제 요청/응답 스펙에 맞게 수정할 것.
    """
    api_url = os.environ["EXAONE_API_URL"]
    api_key = os.environ["EXAONE_API_KEY"]

    response = requests.post(
        api_url,
        headers={"Authorization": f"Bearer {api_key}"},
        json={"prompt": prompt},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["text"]


def ollama_configured():
    return bool(os.environ.get("OLLAMA_MODEL"))


def list_ollama_models(host=None):
    host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    response = requests.get(f"{host}/api/tags", timeout=5)
    response.raise_for_status()
    return [m["name"] for m in response.json().get("models", [])]


def call_ollama_api(prompt):
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL", "qwen3:8b")

    response = requests.post(
        f"{host}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False, "think": False},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def llm_configured():
    return exaone_configured() or ollama_configured()


def generate_minutes(prompt):
    if exaone_configured():
        return call_exaone_api(prompt)
    if ollama_configured():
        return call_ollama_api(prompt)
    raise RuntimeError("연결된 LLM 백엔드(EXAONE/Ollama)가 없습니다.")
