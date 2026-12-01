"""Corpus WER and real-time factor for the frozen audio evaluation."""

from dataclasses import dataclass
import unicodedata


@dataclass(frozen=True)
class Errors:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_words: int = 0

    @property
    def total(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        if self.reference_words == 0:
            raise ValueError("WER needs at least one reference word.")
        return self.total / self.reference_words

    def __add__(self, other: "Errors") -> "Errors":
        return Errors(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference_words + other.reference_words,
        )


def words(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFC", text.casefold())
    # Apostrophes inside a form are ignored. Other punctuation separates words.
    normalized = normalized.replace("'", "").replace("’", "").replace("ʼ", "")
    return "".join(
        char if unicodedata.category(char)[0] in "LMN" else " " for char in normalized
    ).split()


def word_errors(reference: str, prediction: str) -> Errors:
    ref, hyp = words(reference), words(prediction)
    previous = [Errors(insertions=index) for index in range(len(hyp) + 1)]
    for index, expected in enumerate(ref, 1):
        current = [Errors(deletions=index)]
        for column, actual in enumerate(hyp, 1):
            diagonal = previous[column - 1]
            if expected == actual:
                current.append(diagonal)
                continue
            current.append(min(
                diagonal + Errors(substitutions=1),
                previous[column] + Errors(deletions=1),
                current[column - 1] + Errors(insertions=1),
                key=lambda candidate: candidate.total,
            ))
        previous = current
    return previous[-1] + Errors(reference_words=len(ref))


def real_time_factor(transcription_seconds: list[float], audio_seconds: list[float]) -> float:
    if len(transcription_seconds) != len(audio_seconds) or not audio_seconds:
        raise ValueError("Each measured transcription needs one audio duration.")
    if any(value < 0 for value in transcription_seconds) or any(value <= 0 for value in audio_seconds):
        raise ValueError("Expected non-negative timing and positive audio durations.")
    return sum(transcription_seconds) / sum(audio_seconds)
