"""Run the complete voice pipeline over a local browser connection."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import json
import time

from .audio import AudioError, MAX_BYTES, prepare_wav
from .runtime import GemmaWorkerTimeout, GemmaWorkerUnavailable, MAX_TOKENS, Mbaza, open_gemma, timed

STATIC = Path(__file__).parent / "static"


class VoicePipeline:
    def __init__(self, asr, llm):
        self.asr = asr
        self.llm = llm
        self._lock = Lock()

    def run(self, payload: bytes) -> dict:
        with self._lock, TemporaryDirectory(prefix="voice-upload-") as folder:
            audio = Path(folder) / "input.wav"

            def infer():
                duration = prepare_wav(payload, audio)
                transcript = self.asr.transcribe(audio)
                if not transcript:
                    raise AudioError("No speech was transcribed. Try a clearer recording.")
                response = self.llm.generate(transcript)
                if not response.response:
                    raise AudioError("The model returned an empty response. Try another recording.")
                return {"audio_seconds": duration, "transcript": transcript,
                        "response": response.response, "generated_tokens": response.generated_tokens}

            result, seconds, peak = timed(infer)
            return {**result, "pipeline_seconds": seconds, "sampled_process_tree_rss_bytes": peak}


def serve(asr: Path, llm: Path, variant: str, output: Path, port: int, gpu_layers: int,
          native_python: Path | None = None, cpu_memory_mib: int = 8192,
          max_tokens: int = MAX_TOKENS, *, mlx_python: Path | None = None) -> None:
    output.mkdir(parents=True, exist_ok=False)
    with open_gemma(llm, output / "gemma-runtime.log", gpu_layers, native_python,
                    cpu_memory_mib, max_tokens, mlx_python=mlx_python) as model:
        pipeline = VoicePipeline(Mbaza(asr), model)
        with (output / "interactions.jsonl").open("x", encoding="utf-8", buffering=1) as log:
            handler = handler_for(pipeline, variant, log)
            with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
                print(f"{variant} app ready at http://127.0.0.1:{server.server_port}", flush=True)
                server.serve_forever()


def handler_for(pipeline: VoicePipeline, variant: str, log_stream):
    log_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def _respond(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, value: dict) -> None:
            self._respond(status, json.dumps(value, ensure_ascii=False).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path == "/":
                self._respond(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/app.js":
                self._respond(200, (STATIC / "app.js").read_bytes(), "text/javascript; charset=utf-8")
            elif self.path == "/api/configuration":
                self._json(200, {"variant": variant})
            else:
                self._json(404, {"error": "Page not found."})

        def do_POST(self) -> None:
            if self.path != "/api/voice":
                self._json(404, {"error": "Page not found."})
                return
            status = 200
            received = time.perf_counter()
            try:
                size = int(self.headers.get("Content-Length") or "0")
                if not 0 < size <= MAX_BYTES:
                    raise AudioError("Choose a non-empty WAV file up to 12 MiB.")
                self.connection.settimeout(15)
                try:
                    payload = self.rfile.read(size)
                except TimeoutError as error:
                    raise AudioError("The audio upload timed out. Try uploading the WAV again.") from error
                if len(payload) != size:
                    raise AudioError("The audio upload was incomplete.")
                result = pipeline.run(payload)
            except AudioError as error:
                status, result = 400, {"error": str(error)}
            except ValueError:
                status, result = 400, {"error": "The audio request could not be read."}
            except GemmaWorkerTimeout:
                status, result = 504, {"error": "Gemma timed out. Restart the app to reload the local model."}
            except GemmaWorkerUnavailable:
                status, result = 503, {"error": "Gemma is unavailable. Restart the app to reload the local model."}
            except TimeoutError:
                status, result = 504, {"error": "Local model processing timed out. Try again in a moment."}
            except Exception as error:
                self.log_error("Voice processing failed (%s)", type(error).__name__)
                status, result = 500, {"error": "Local model processing failed. Check the server output."}
            entry = {"status": status, "variant": variant, **result,
                     "request_to_response_ready_seconds": time.perf_counter() - received}
            with log_lock:
                log_stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._json(status, entry)

    return Handler
