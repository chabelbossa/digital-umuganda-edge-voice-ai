from array import array
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
import csv
import json
import sys
import tempfile
import unittest
import wave
from unittest.mock import Mock, patch

from tools.propagation import demonstrate
from voice_assessment.app import VoicePipeline
from voice_assessment.audio import AudioError, validate_wav
from voice_assessment.benchmark import completed_prompt_groups, summarize
from voice_assessment.inputs import freeze, freeze_llm, load_frozen
from voice_assessment.metrics import Errors, real_time_factor, word_errors, words
from voice_assessment.runtime import GemmaWorkerTimeout, GemmaWorkerUnavailable, Generation, NativeGemma


def make_wav(value: int = 800, seconds: int = 1) -> bytes:
    file = BytesIO()
    with wave.open(file, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(array("h", [value] * (16000 * seconds)).tobytes())
    return file.getvalue()


class TestMetrics(unittest.TestCase):
    def test_normalization_keeps_orthography_and_numbers(self):
        self.assertEqual(words("N’ABANA, 12; CaFE\u0301."), ["nabana", "12", "café"])

    def test_corpus_word_errors(self):
        first = word_errors("a b c", "a d c")
        second = word_errors("a", "x a y")
        third = word_errors("a x", "a")
        result = first + second + third
        self.assertEqual(result, Errors(1, 1, 2, 6))
        self.assertAlmostEqual(result.wer, 4 / 6)

    def test_rtf_uses_summed_durations(self):
        self.assertEqual(real_time_factor([0.5, 0.5], [1, 3]), 0.25)
        with self.assertRaises(ValueError):
            real_time_factor([0.5], [1, 3])

    def test_summary_uses_three_timings_and_excludes_warmup(self):
        rows = [
            dict(input_id="test", reference="a b", output="a", audio_seconds=4,
                 peak_rss_bytes=peak, duration_seconds=duration, phase=phase)
            for duration, peak, phase in ((10, 400, "warmup"), (2, 200, "measured"),
                                          (1, 100, "measured"), (3, 300, "measured"))
        ]
        self.assertEqual(summarize("asr", rows)["median_inference_seconds"], 2)
        self.assertEqual(summarize("asr", rows)["peak_rss_bytes"], 300)
        self.assertEqual(summarize("asr", rows)["wer"], 0.5)
        with self.assertRaisesRegex(ValueError, "three measured"):
            summarize("asr", rows[:-1])

    def test_continuation_reuses_complete_groups_only(self):
        config = dict(stage="llm", variant="baseline", environment={}, manifest_sha256="frozen",
                      model_sha256="original", settings={"max_tokens": 32}, llm_runtime_version="same",
                      warmups_per_input=1, measured_runs_per_input=3)
        cases = [{"id": name, "text": name, "expected": "phrase"} for name in ("complete", "partial")]
        rows = [
            dict(input_id=case["id"], prompt=case["text"], expected=case["expected"],
                 phase="measured" if repeat else "warmup", repetition=repeat, output="response")
            for case in cases for repeat in range(4)
        ]
        with tempfile.TemporaryDirectory() as folder:
            previous = Path(folder)
            (previous / "configuration.json").write_text(json.dumps(config))
            (previous / "observations.jsonl").write_text("\n".join(json.dumps(row) for row in rows[:-1]))
            self.assertEqual(completed_prompt_groups(previous, config, cases), {"complete": rows[:4]})
            with self.assertRaisesRegex(ValueError, "different settings"):
                completed_prompt_groups(previous, {**config, "settings": {"max_tokens": 64}}, cases)


class TestAudioAndPipeline(unittest.TestCase):
    def test_wav_validation(self):
        self.assertEqual(validate_wav(make_wav()), 1)
        for payload in (b"image", make_wav(0), make_wav()[:-16]):
            with self.subTest(length=len(payload)), self.assertRaises(AudioError):
                validate_wav(payload)

    def test_pipeline_keeps_real_input_errors_out_of_generation(self):
        class ASR:
            def transcribe(self, path):
                return "Ikibazo"

        class LLM:
            calls = 0

            def generate(self, prompt):
                self.calls += 1
                return Generation("Igisubizo", 5)

        llm = LLM()
        pipeline = VoicePipeline(ASR(), llm)
        with self.assertRaises(AudioError):
            pipeline.run(make_wav(0))
        self.assertEqual(llm.calls, 0)
        self.assertEqual(pipeline.run(make_wav())["response"], "Igisubizo")
        self.assertEqual(pipeline.run(make_wav())["transcript"], "Ikibazo")
        self.assertEqual(llm.calls, 2)

    def test_worker_timeout_marks_subsequent_requests_as_unavailable(self):
        model = NativeGemma(Path(__file__), Path("unused.log"), Path(sys.executable))
        worker = model.process = Mock()
        worker.poll.side_effect = [None, None, 0]
        with patch("voice_assessment.runtime.select.select", return_value=([], [], [])):
            with self.assertRaises(GemmaWorkerTimeout):
                model.generate("Ikibazo")
            with self.assertRaises(GemmaWorkerUnavailable):
                model.generate("Ikibazo")
        worker.terminate.assert_called_once()


class TestErrorPropagation(unittest.TestCase):
    def test_uses_selected_real_error_with_same_question_and_no_synthetic_substitute(self):
        model = Mock()
        model.generate.side_effect = [Generation("Oya", 1), Generation("Yego", 1)]
        records = [
            {"phase": "measured", "input_id": "clean", "reference": "Yego.", "output": "yego"},
            {"phase": "measured", "input_id": "changed", "reference": "Ibyo ntavuze.", "output": "ibyo navuze"},
        ]
        with tempfile.TemporaryDirectory() as folder, patch("tools.propagation.open_gemma", return_value=nullcontext(model)):
            root = Path(folder)
            raw = root / "observations.jsonl"
            raw.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "reserved for a run with zero measured errors"):
                demonstrate(raw, root, root / "synthetic", "Oya", 0, input_id="clean")
            demonstrate(raw, root, root / "real", None, 0, input_id="changed", question="Ese yavuze?")
            evidence = json.loads((root / "real/comparison.json").read_text())
            self.assertEqual(evidence["origin"], "measured_asr_error")
            self.assertEqual(evidence["prompt_to_reference"], "Ibyavuzwe: ibyo ntavuze\nIkibazo: Ese yavuze?")
            self.assertEqual(evidence["prompt_to_actual_or_perturbed"], "Ibyavuzwe: ibyo navuze\nIkibazo: Ese yavuze?")
            self.assertEqual(evidence["response_to_actual_or_perturbed"], "Yego")


class TestFrozenInputs(unittest.TestCase):
    def test_llm_can_be_frozen_without_unverified_asr_clips(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prompts = root / "prompts.json"
            output = root / "llm-frozen.json"
            rows = [
                {"id": f"p-{i}", "task": f"task-{i%3}", "text": "Inama", "expected": "One sentence"}
                for i in range(5)
            ]
            prompts.write_text(json.dumps(rows), encoding="utf-8")
            freeze_llm(prompts, output)
            manifest = load_frozen(output)
            self.assertEqual(manifest["scope"], "llm_only")
            self.assertEqual(manifest["clips"], [])
            self.assertEqual(manifest["prompts"], rows)
            with self.assertRaises(FileExistsError):
                freeze_llm(prompts, output)

    def test_human_review_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            clips, prompts, frozen = (root / name for name in ("review.csv", "prompts.json", "frozen.json"))
            for index in range(10):
                (root / f"{index}.wav").write_bytes(make_wav(800 + index, seconds=13))
            prompts.write_text(json.dumps([
                {"id": str(i), "task": str(i % 3), "text": "Icyitegererezo", "expected": "draft"}
                for i in range(5)
            ]))
            fields = ["id", "audio_path", "transcript", "verified_by", "source_url", "permission"]

            def reviewed_inputs(name):
                with clips.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    for index in range(10):
                        writer.writerow((index, f"{index}.wav", "Icyitegererezo", name, "test", "test"))

            reviewed_inputs("")
            with self.assertRaisesRegex(ValueError, "reviewer"):
                freeze(clips, prompts, "test reviewer", frozen)
            reviewed_inputs("test reviewer")
            freeze(clips, prompts, "test reviewer", frozen)
            self.assertEqual(len(load_frozen(frozen)["clips"]), 10)
            (root / "1.wav").write_bytes(make_wav(2500, seconds=13))
            with self.assertRaisesRegex(ValueError, "changed after freeze"):
                load_frozen(frozen)


if __name__ == "__main__":
    unittest.main()
