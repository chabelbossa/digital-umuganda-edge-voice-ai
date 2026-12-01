"""Load the supplied NeMo checkpoint and run local GGUF text inference."""

from dataclasses import dataclass
from http.client import HTTPConnection
from pathlib import Path
from threading import Event, Thread
import json
import os
import secrets
import select
import socket
import subprocess
import time
from collections.abc import Callable

SYSTEM_PROMPT = "Answer in Kinyarwanda. Follow the user's instructions and use only the supplied facts when a passage is given."
MAX_TOKENS = 128
CONTEXT_SIZE = 2048


@dataclass(frozen=True)
class Generation:
    response: str
    generated_tokens: int
    mlx_peak_allocator_bytes: int | None = None


class GemmaWorkerUnavailable(RuntimeError):
    """The local subprocess cannot handle another request."""


class GemmaWorkerTimeout(TimeoutError):
    """A timed-out request forced the local subprocess to terminate."""


class PeakRSS:
    """Sample the peak sum of RSS for the named process and its descendants."""

    interval_seconds = 0.025

    def __init__(self, pid: int | None = None):
        self.pid = os.getpid() if pid is None else pid
        self.peak_bytes: int | None = None
        self._stop = Event()
        self._watcher = Thread(target=self._watch, daemon=True)

    def _sample(self) -> None:
        import psutil

        try:
            root = psutil.Process(self.pid)
            processes = [root, *root.children(recursive=True)]
            memory = 0
            for process in processes:
                try:
                    memory += process.memory_info().rss
                except psutil.NoSuchProcess:
                    continue
            self.peak_bytes = max(self.peak_bytes or 0, memory)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return

    def _watch(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def __enter__(self) -> "PeakRSS":
        self._sample()
        self._watcher.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._watcher.join()
        self._sample()


class Mbaza:
    def __init__(self, checkpoint: Path):
        self.checkpoint = checkpoint.resolve(strict=True)
        from nemo.collections.asr.models import ASRModel

        start = time.perf_counter()
        self.model = ASRModel.restore_from(str(self.checkpoint), map_location="cpu")
        self.model.eval()
        self.load_seconds = time.perf_counter() - start

    def transcribe(self, audio: Path) -> str:
        result = self.model.transcribe([str(audio)], batch_size=1)
        hypothesis = result[0]
        return (hypothesis if isinstance(hypothesis, str) else hypothesis.text).strip()


class LocalGemma:
    """Serve one explicit model on a fresh IPv4 loopback port."""

    def __init__(self, checkpoint: Path, log: Path, gpu_layers: int, *,
                 binary: str = "llama-server", timeout: float = 300, max_tokens: int = MAX_TOKENS):
        self.checkpoint = checkpoint.resolve(strict=True)
        self.api_key = secrets.token_urlsafe(32)
        self.log_path = log
        self.timeout = timeout
        self.max_tokens = max_tokens
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            self.port = listener.getsockname()[1]
        self.command = [
            binary, "--model", str(self.checkpoint), "--host", "127.0.0.1",
            "--port", str(self.port), "--ctx-size", str(CONTEXT_SIZE),
            "--parallel", "1", "--gpu-layers", str(gpu_layers), "--fit", "off",
            "--jinja", "--no-warmup", "--no-webui",
        ]

    def __enter__(self) -> "LocalGemma":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("xb") as log:
            start = time.perf_counter()
            self.process = subprocess.Popen(
                self.command, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env={**os.environ, "LLAMA_API_KEY": self.api_key},
            )
        try:
            while time.perf_counter() - start < self.timeout:
                if self.process.poll() is not None:
                    raise RuntimeError(f"llama-server exited during load. See {self.log_path}.")
                try:
                    status, _ = self._request("GET", "/health", timeout=2)
                    if status == 200:
                        self.load_seconds = time.perf_counter() - start
                        return self
                except OSError:
                    pass
                time.sleep(0.1)
            raise TimeoutError(f"llama-server did not become ready. See {self.log_path}.")
        except BaseException:
            self.__exit__()
            raise

    @property
    def pid(self) -> int:
        return self.process.pid

    def _request(self, method: str, path: str, payload: dict | None = None,
                 *, timeout: float = 180) -> tuple[int, bytes]:
        connection = HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            body = json.dumps(payload).encode("utf-8") if payload is not None else None
            connection.request(method, path, body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
            })
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def generate(self, prompt: str) -> Generation:
        status, response = self._request("POST", "/v1/chat/completions", {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "seed": 17,
            "stream": False,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        if status != 200:
            raise RuntimeError(f"Local generation failed with HTTP {status}. See {self.log_path}.")
        data = json.loads(response)
        choice = data["choices"][0]
        return Generation(
            (choice["message"]["content"] or "").strip(),
            int(data["usage"]["completion_tokens"]),
        )

    def __exit__(self, *args: object) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class NativeGemma:
    """Load the supplied Safetensors directly in an isolated local process."""

    def __init__(self, checkpoint: Path, log: Path, python: Path, cpu_memory_mib: int = 8192,
                 max_tokens: int = MAX_TOKENS, *, mlx: bool = False):
        self.source = checkpoint.resolve(strict=True)
        self.log_path = log
        self.request_timeout = max(600, max_tokens * 60 + 180)
        worker = "voice_assessment.mlx_worker" if mlx else "voice_assessment.gemma_worker"
        self.command = [str(python.absolute()), "-B", "-m", worker,
                        str(self.source), "--max-tokens", str(max_tokens)]
        if not mlx:
            self.command.extend(("--cpu-memory-mib", str(cpu_memory_mib)))

    def __enter__(self) -> "NativeGemma":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        # NeMo can prepend its Torch library directory to the macOS loader path.
        env.pop("DYLD_LIBRARY_PATH", None)
        with self.log_path.open("xb") as log:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                text=True, env=env,
            )
        try:
            ready = self._read()
            if ready.get("status") != "ready":
                raise RuntimeError(f"Gemma never became ready. See {self.log_path}.")
            self.device_map = ready["device_map"]
            self.load_seconds = time.perf_counter() - started
            return self
        except BaseException:
            self.__exit__()
            raise

    @property
    def pid(self) -> int:
        return self.process.pid

    def _read(self) -> dict:
        if not select.select([self.process.stdout], [], [], self.request_timeout)[0]:
            raise TimeoutError(f"Gemma did not respond. See {self.log_path}.")
        line = self.process.stdout.readline()
        if not line:
            raise GemmaWorkerUnavailable(f"Gemma exited. See {self.log_path}.")
        return json.loads(line)

    def generate(self, prompt: str) -> Generation:
        if self.process.poll() is not None:
            raise GemmaWorkerUnavailable(f"Gemma exited. See {self.log_path}.")
        try:
            self.process.stdin.write(json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError as error:
            raise GemmaWorkerUnavailable(f"Gemma exited. See {self.log_path}.") from error
        try:
            result = self._read()
        except TimeoutError as error:
            self.__exit__()
            raise GemmaWorkerTimeout(f"Gemma was stopped after timing out. See {self.log_path}.") from error
        if "error" in result:
            raise RuntimeError(f"Native generation failed: {result['error']}")
        return Generation(result["response"], result["generated_tokens"],
                          result.get("mlx_peak_allocator_bytes"))

    def __exit__(self, *args: object) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


def open_gemma(checkpoint: Path, log: Path, gpu_layers: int,
               native_python: Path | None = None, cpu_memory_mib: int = 8192,
               max_tokens: int = MAX_TOKENS, *, mlx_python: Path | None = None):
    if not 0 < max_tokens < CONTEXT_SIZE:
        raise ValueError("The output limit must be positive and smaller than the context size.")
    if mlx_python is not None:
        if native_python is not None or gpu_layers:
            raise ValueError("Select only the MLX runtime. It places the model on Metal.")
        return NativeGemma(checkpoint, log, mlx_python, max_tokens=max_tokens, mlx=True)
    if native_python is not None:
        if gpu_layers or cpu_memory_mib <= 0:
            raise ValueError("The native Gemma path requires CPU execution and a positive RAM budget.")
        return NativeGemma(checkpoint, log, native_python, cpu_memory_mib, max_tokens)
    return LocalGemma(checkpoint, log, gpu_layers, max_tokens=max_tokens)


def timed(operation: Callable, pid: int | None = None) -> tuple[object, float, int | None]:
    with PeakRSS(pid) as memory:
        start = time.perf_counter()
        result = operation()
        elapsed = time.perf_counter() - start
    return result, elapsed, memory.peak_bytes
