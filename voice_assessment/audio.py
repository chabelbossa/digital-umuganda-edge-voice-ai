"""Validate an uploaded WAV and prepare 16 kHz mono PCM for the local decoder."""

from array import array
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

MAX_BYTES = 12 * 1024 * 1024
MAX_SECONDS = 60


class AudioError(ValueError):
    """A user-correctable audio input failure."""


def validate_wav(payload: bytes, *, check_silence: bool = True) -> float:
    if not payload or len(payload) > MAX_BYTES:
        raise AudioError("Choose a non-empty WAV file up to 12 MiB.")
    try:
        with wave.open(BytesIO(payload), "rb") as stream:
            rate = stream.getframerate()
            channels = stream.getnchannels()
            frames = stream.getnframes()
            if not 8000 <= rate <= 96000 or channels not in (1, 2) or stream.getsampwidth() != 2:
                raise AudioError("Use 16-bit PCM WAV, mono or stereo, from 8 to 96 kHz.")
            duration = frames / rate
            if not 0.1 <= duration <= MAX_SECONDS:
                raise AudioError("Use audio between 0.1 and 60 seconds long.")
            samples = stream.readframes(frames)
    except (EOFError, wave.Error) as error:
        raise AudioError("The file could not be read as a PCM WAV.") from error
    if len(samples) != frames * channels * 2:
        raise AudioError("The WAV file is truncated.")
    if check_silence:
        values = array("h", samples)
        if sys.byteorder == "big":
            values.byteswap()
        if max(abs(sample) for sample in values) < 64:
            raise AudioError("The audio is silent or too quiet. Try another recording.")
    return duration


def prepare_wav(payload: bytes, destination: Path) -> float:
    duration = validate_wav(payload)
    with wave.open(BytesIO(payload), "rb") as stream:
        native = stream.getframerate() == 16000 and stream.getnchannels() == 1
    if native:
        destination.write_bytes(payload)
        return duration
    with tempfile.TemporaryDirectory(prefix="voice-decode-") as temp:
        source = Path(temp) / "source.wav"
        source.write_bytes(payload)
        try:
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                 "-f", "wav", "-i", str(source), "-ar", "16000", "-ac", "1",
                 "-c:a", "pcm_s16le", "-f", "wav", str(destination)],
                check=True, capture_output=True, timeout=30,
            )
        except (FileNotFoundError, subprocess.SubprocessError) as error:
            raise AudioError("Audio conversion failed. Try a 16 kHz mono PCM WAV.") from error
    return duration
