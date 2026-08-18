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

    def test_relative_pitch_labels_lower_as_male_when_gap_is_large(self):
        """198Hz vs 268Hz처럼 둘 다 165Hz를 넘어도, 차이가 크면 낮은 쪽을 남자로 본다."""
        diarization = FakeDiarization([(0.0, 1.0, "SPEAKER_00"), (2.0, 3.0, "SPEAKER_01")])
        names = pipeline.build_speaker_display_names(
            diarization, {"SPEAKER_00": 268.0, "SPEAKER_01": 198.0}
        )
        self.assertEqual(names["SPEAKER_00"], "여자1")
        self.assertEqual(names["SPEAKER_01"], "남자1")

    def test_ambiguous_single_pitch_uses_generic_label(self):
        diarization = FakeDiarization([(0.0, 1.0, "SPEAKER_00")])
        names = pipeline.build_speaker_display_names(diarization, {"SPEAKER_00": 175.0})
        self.assertEqual(names["SPEAKER_00"], "화자1")

    def test_missing_pitch_uses_generic_label_not_female(self):
        diarization = FakeDiarization([(0.0, 1.0, "SPEAKER_00")])
        names = pipeline.build_speaker_display_names(diarization, {"SPEAKER_00": None})
        self.assertEqual(names["SPEAKER_00"], "화자1")


class StabilizeF0Test(unittest.TestCase):
    def test_folds_octave_doubles_toward_lower_cluster(self):
        freqs = [99.0] * 20 + [198.0] * 12
        self.assertLess(pipeline.stabilize_f0(freqs), 130)

    def test_keeps_high_female_pitch_without_lower_cluster(self):
        freqs = [268.0] * 30
        self.assertGreater(pipeline.stabilize_f0(freqs), 240)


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


class MergeDualStreamLinesTest(unittest.TestCase):
    def test_drops_mic_line_when_loopback_has_similar_overlapping_speech(self):
        mic = [(0.0, 1.2, "화자2", "다음 안건은 매출입니다")]
        loop = [(0.1, 1.3, "화자1", "다음 안건은 매출입니다")]
        merged = pipeline.merge_dual_stream_lines(mic, loop)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0][2], "화자1")

    def test_keeps_distinct_mic_and_loop_utterances(self):
        mic = [(0.0, 1.0, "화자2", "제 의견은 보류입니다")]
        loop = [(2.0, 3.0, "화자1", "알겠습니다")]
        merged = pipeline.merge_dual_stream_lines(mic, loop)
        self.assertEqual(len(merged), 2)


class MixLiveStreamsTest(unittest.TestCase):
    def test_mixes_and_pads_to_longer_stream(self):
        from pipeline.live import mix_live_streams

        mic = np.ones(4, dtype=np.float32)
        loop = np.ones(8, dtype=np.float32) * 0.5
        mixed = mix_live_streams(mic, loop)
        self.assertEqual(len(mixed), 8)
        self.assertAlmostEqual(float(mixed[0]), 0.75, places=5)


class LiveMeetingSessionWhisperTest(unittest.TestCase):
    def test_transcribe_mixed_uses_whisper_without_diarize(self):
        session = pipeline.LiveMeetingSession()

        def fake_transcribe_live_chunk(chunk_file, speaker_name="화자1", time_offset=0.0, hint_terms=None, previous_lines=None, **kwargs):
            return [(time_offset + 0.1, time_offset + 0.5, speaker_name, "회의를 시작하겠습니다")]

        with mock.patch("pipeline.live.transcribe_live_chunk", side_effect=fake_transcribe_live_chunk):
            session._transcribe_mixed(np.full(16000, 0.05, dtype=np.float32), time_offset=3.0)

        self.assertEqual(len(session._all_transcript_lines), 1)
        self.assertEqual(session._all_transcript_lines[0][2], "화자1")
        self.assertEqual(session._all_transcript_lines[0][3], "회의를 시작하겠습니다")

    def test_finalize_reprocesses_full_recording(self):
        session = pipeline.LiveMeetingSession()
        session._all_transcript_lines = [(0.0, 1.0, "화자1", "라이브 임시")]
        session._recording_path = "unused.wav"
        final = {
            "display_names": {"SPEAKER_00": "남자1"},
            "pitch_by_label": {"남자1": 120.0},
            "transcript_lines": [(0.0, 1.0, "남자1", "최종 전사")],
            "transcript_text": "남자1: 최종 전사",
            "prompt": "x",
            "minutes": "회의록",
        }
        with mock.patch("pipeline.live.process_audio_file", return_value=final), mock.patch(
            "os.path.isfile", return_value=True
        ), mock.patch("os.path.getsize", return_value=8000), mock.patch("os.remove"):
            result = session._finalize_result()
        self.assertEqual(result["transcript_lines"][0][3], "최종 전사")
        self.assertEqual(result["minutes"], "회의록")


class WhisperInitialPromptTest(unittest.TestCase):
    def test_empty_without_hints_returns_none(self):
        self.assertIsNone(pipeline.build_whisper_initial_prompt())

    def test_appends_hint_terms_without_instruction_sentence(self):
        prompt = pipeline.build_whisper_initial_prompt(hint_terms="김철수, EXAONE")
        self.assertIn("김철수", prompt)
        self.assertIn("EXAONE", prompt)
        self.assertNotIn("고유명사와 숫자는", prompt)
        self.assertNotIn("받아 적으세요", prompt)

    def test_uses_only_last_two_real_utterances(self):
        lines = [
            (0.0, 1.0, "화자1", "첫번째"),
            (1.0, 2.0, "화자2", "두번째"),
            (2.0, 3.0, "화자1", "세번째"),
        ]
        prompt = pipeline.build_whisper_initial_prompt(previous_lines=lines)
        self.assertNotIn("첫번째", prompt)
        self.assertIn("두번째", prompt)
        self.assertIn("세번째", prompt)

    def test_skips_youtube_hallucination_in_previous_context(self):
        lines = [
            (0.0, 1.0, "화자1", "시청해주셔서 감사합니다"),
            (1.0, 2.0, "화자2", "다음 안건은 매출입니다"),
        ]
        prompt = pipeline.build_whisper_initial_prompt(previous_lines=lines)
        self.assertNotIn("시청해주셔서", prompt)
        self.assertIn("매출", prompt)

    def test_detects_prompt_leak_and_thanks_for_watching(self):
        self.assertTrue(pipeline.is_stt_hallucination("고유명사와 숫자는 정확히 받아 적으세요"))
        self.assertTrue(pipeline.is_stt_hallucination("시청해주셔서 감사합니다"))
        self.assertTrue(pipeline.is_stt_hallucination("수고하셨습니다"))
        self.assertTrue(pipeline.is_stt_hallucination("감사합니다."))
        self.assertTrue(pipeline.is_stt_hallucination("고맙습니다"))
        self.assertTrue(pipeline.is_stt_hallucination("고맙습니다."))
        self.assertFalse(pipeline.is_stt_hallucination("다음 안건은 매출입니다"))
        self.assertFalse(pipeline.is_stt_hallucination("감사합니다 다음 주까지 부탁드립니다"))

    def test_stays_within_char_limit(self):
        long_hint = "용어" * 200
        prompt = pipeline.build_whisper_initial_prompt(hint_terms=long_hint)
        self.assertLessEqual(len(prompt), 220)


if __name__ == "__main__":
    unittest.main()
