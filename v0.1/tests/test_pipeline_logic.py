"""pipeline.py의 순수 로직(모델 다운로드/오디오 없이 검증 가능한 부분)에 대한 단위 테스트.

diarize_and_transcribe 등 실제 pyannote/whisper 모델을 돌리는 함수는 무거운 모델 다운로드가
필요해서 여기서는 다루지 않는다. 대신 화자 이름 매핑, 회의록 텍스트 파싱, 청크 간 화자
매칭(SpeakerRegistry), 롤링 요약 프롬프트 전환처럼 순수 로직이면서도 회귀가 잦은 부분을 검증한다.

실행: python -m unittest discover -s tests
"""

import os
import sys
import unittest
from collections import namedtuple
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import pipeline

FakeTurn = namedtuple("FakeTurn", ["start", "end"])


class FakeDiarization:
    """diarization.itertracks(yield_label=True)만 흉내 내는 최소 스텁."""

    def __init__(self, tracks):
        self._tracks = tracks  # [(start, end, label)]

    def itertracks(self, yield_label=True):
        for start, end, label in self._tracks:
            yield FakeTurn(start, end), None, label


class ParseMinutesSectionsTest(unittest.TestCase):
    def test_splits_by_heading(self):
        text = "## 회의 요약\n요약 내용\n\n## 결정사항\n결정 내용"
        sections = pipeline.parse_minutes_sections(text)
        self.assertEqual(sections, [("회의 요약", "요약 내용"), ("결정사항", "결정 내용")])

    def test_no_heading_falls_back_to_single_section(self):
        sections = pipeline.parse_minutes_sections("그냥 텍스트")
        self.assertEqual(sections, [("회의록", "그냥 텍스트")])


class BuildSpeakerDisplayNamesTest(unittest.TestCase):
    def test_orders_by_first_appearance_and_genders_by_pitch(self):
        diarization = FakeDiarization(
            [
                (0.0, 1.0, "SPEAKER_01"),
                (2.0, 3.0, "SPEAKER_00"),
                (4.0, 5.0, "SPEAKER_01"),
            ]
        )
        pitch_by_label = {"SPEAKER_00": 120.0, "SPEAKER_01": 220.0}
        names = pipeline.build_speaker_display_names(diarization, pitch_by_label)
        # SPEAKER_01이 0.0초에 먼저 등장하므로 먼저 번호가 매겨진다
        self.assertEqual(names["SPEAKER_01"], "여자1")
        self.assertEqual(names["SPEAKER_00"], "남자1")


class SpeakerRegistryTest(unittest.TestCase):
    def test_pitch_only_matching_reuses_same_name_within_tolerance(self):
        registry = pipeline.SpeakerRegistry(match_tolerance_hz=35)
        name1 = registry.resolve(150.0)
        name2 = registry.resolve(160.0)  # 10Hz 차이 -> tolerance 이내
        self.assertEqual(name1, name2)

    def test_pitch_only_matching_splits_when_far_apart(self):
        registry = pipeline.SpeakerRegistry(match_tolerance_hz=35)
        name1 = registry.resolve(120.0)
        name2 = registry.resolve(220.0)  # 100Hz 차이 -> tolerance 초과
        self.assertNotEqual(name1, name2)

    def test_embedding_match_overrides_pitch_when_available(self):
        registry = pipeline.SpeakerRegistry(embedding_similarity_threshold=0.9)
        vec_a = np.array([1.0, 0.0, 0.0])
        vec_a_close = np.array([0.99, 0.01, 0.0])
        name1 = registry.resolve(120.0, embedding=vec_a)
        # 피치는 100Hz나 차이 나지만 임베딩(성문 벡터)이 거의 동일 -> 같은 화자로 매칭돼야 함
        name2 = registry.resolve(220.0, embedding=vec_a_close)
        self.assertEqual(name1, name2)


class BuildRollingPromptTest(unittest.TestCase):
    def test_short_transcript_uses_full_prompt(self):
        lines = [(0.0, 1.0, "화자1", "안녕하세요")]
        prompt = pipeline.build_rolling_prompt(lines, previous_summary=None)
        self.assertIn("안녕하세요", prompt)
        self.assertNotIn("지금까지의 요약", prompt)

    def test_long_transcript_switches_to_rolling_mode(self):
        lines = [(float(i), float(i) + 1, "화자1", "가" * 200) for i in range(60)]
        prompt = pipeline.build_rolling_prompt(lines, previous_summary="이전 요약입니다")
        self.assertIn("지금까지의 요약", prompt)
        self.assertIn("이전 요약입니다", prompt)


class PadToLengthTest(unittest.TestCase):
    def test_pads_shorter_array_with_zeros(self):
        result = pipeline._pad_to_length(np.array([1.0, 2.0], dtype=np.float32), 4)
        np.testing.assert_array_equal(result, np.array([1.0, 2.0, 0.0, 0.0], dtype=np.float32))

    def test_leaves_already_long_enough_array_unchanged(self):
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = pipeline._pad_to_length(arr, 3)
        np.testing.assert_array_equal(result, arr)


class LiveMeetingSessionDualStreamTest(unittest.TestCase):
    """LiveMeetingSession()은 생성만으로는(.start()를 부르지 않는 한) 마이크/스피커
    장치를 열지 않으므로, 오디오 하드웨어 없이도 _flush_chunk의 분기 로직을 검증할 수 있다."""

    def test_include_system_audio_true_diarizes_both_streams_and_merges_sorted(self):
        # 헤드셋 없이 스피커로 재생하면 상대방 목소리가 마이크에도 그대로 들어올 수
        # 있으므로(음향 누설), 마이크 쪽도 화자분리를 거쳐야 한다 — "항상 나 한 명"으로
        # 고정하면 안 됨. 이 테스트는 마이크/시스템 사운드 두 스트림 모두
        # process_audio_chunk(화자분리)를 거치고, 시간순으로 병합되는지 확인한다.
        session = pipeline.LiveMeetingSession(chunk_seconds=6, include_system_audio=True)

        def fake_process_audio_chunk(chunk_file, registry, time_offset=0.0, num_speakers=None, hint_terms=None):
            if "mic" in os.path.basename(chunk_file):
                return [(time_offset + 0.5, time_offset + 1.0, "화자2", "마이크 스트림 발화")]
            return [(time_offset + 0.1, time_offset + 0.6, "화자1", "시스템 사운드 스트림 발화")]

        with mock.patch.object(pipeline, "process_audio_chunk", side_effect=fake_process_audio_chunk):
            mic_blocks = [np.zeros(16000, dtype=np.float32)]
            loop_blocks = [np.zeros(16000, dtype=np.float32)]
            session._flush_chunk(mic_blocks, loop_blocks)

        lines = session._all_transcript_lines
        self.assertEqual(len(lines), 2)
        speakers = {l[2] for l in lines}
        self.assertEqual(speakers, {"화자1", "화자2"})
        # 시스템 사운드 발화(0.1~0.6)가 마이크 발화(0.5~1.0)보다 먼저 시작하므로 앞에 와야 함
        self.assertEqual(lines[0][2], "화자1")
        self.assertEqual(lines[1][2], "화자2")

    def test_include_system_audio_false_uses_single_diarized_stream(self):
        session = pipeline.LiveMeetingSession(chunk_seconds=6, include_system_audio=False)
        calls = {"process_audio_chunk": 0}

        def fake_process_audio_chunk(chunk_file, registry, time_offset=0.0, num_speakers=None, hint_terms=None):
            calls["process_audio_chunk"] += 1
            return [(time_offset + 0.1, time_offset + 0.5, "남자1", "발화")]

        with mock.patch.object(pipeline, "process_audio_chunk", side_effect=fake_process_audio_chunk):
            session._flush_chunk([np.zeros(16000, dtype=np.float32)], [])

        # 대면 회의 모드(include_system_audio=False)에서는 화자분리가 한 번만 돌아야 한다
        # (마이크+시스템 사운드를 합친 단일 스트림).
        self.assertEqual(calls["process_audio_chunk"], 1)
        self.assertEqual(len(session._all_transcript_lines), 1)


if __name__ == "__main__":
    unittest.main()
