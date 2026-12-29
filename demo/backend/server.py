"""Loopback-only HTTP service for the SLM-SS demo (started by demo/app.py)."""

from __future__ import annotations

import copy
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, unquote, urlsplit

import numpy as np
import soundfile as sf

DEMO = Path(__file__).resolve().parents[1]
WEB = (DEMO / "web").resolve()
SAMPLE = DEMO.parent / "examples/2mix/mixture.wav"
MAX_BYTES = 64 * 1024 * 1024
RATE = 16000
WINDOW = 20
FORMATS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".oga", ".webm", ".weba", ".mp4"}
MAX_JOBS = max(1, int(os.getenv("SLMSS_MAX_INFLIGHT_JOBS", "2")))
RELEASE_AFTER = int(os.getenv("SLMSS_IDLE_RELEASE_SECONDS", "180"))
RETAIN_FOR = int(os.getenv("SLMSS_RESULT_TTL_SECONDS", "21600"))


def find_ffmpeg():
    command = shutil.which("ffmpeg")
    if command:
        return command
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Install ffmpeg or run python -m pip install imageio-ffmpeg.") from exc


def prepare_audio(ffmpeg: str, source: Path, target: Path) -> dict:
    """Bound the decoded prefix even when an upload has missing duration metadata."""
    command = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-threads", "1",
        "-protocol_whitelist", "file", "-format_whitelist", "wav,flac,mp3,mov,aac,ogg,matroska,webm",
        "-i", str(source), "-t", str(WINDOW), "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_f32le", str(target),
    ]
    try:
        subprocess.run(command, check=True, timeout=90, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as exc:
        raise ValueError("无法读取音频，请尝试 WAV、FLAC 或 MP3 文件。") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("读取音频超时，请换一段较短的录音。") from exc

    audio, rate = sf.read(target, dtype="float32", frames=WINDOW * RATE + 1)
    if rate != RATE or audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("音频格式异常，或含有无效采样。")
    if len(audio) < 2 * RATE:
        raise ValueError("请使用至少 2 秒的录音。")
    if len(audio) > WINDOW * RATE:
        audio = audio[:WINDOW * RATE]
        sf.write(target, audio, RATE, subtype="FLOAT")
    if np.mean(np.square(audio, dtype=np.float64)) < 1e-10:
        raise ValueError("音频接近静音，请检查麦克风或选择其他录音。")
    return dict(processed_input_duration=len(audio) / RATE,
                input_may_be_truncated=len(audio) == WINDOW * RATE)


def select_device(requested: str) -> dict:
    import torch

    cuda = torch.cuda.is_available()
    mps = torch.backends.mps.is_available()
    if requested == "auto":
        requested = "cuda" if cuda else "mps" if mps else "auto"
    if not {"cuda": cuda, "mps": mps, "cpu": True}.get(requested):
        raise RuntimeError("No suitable accelerator. Check CUDA or MPS, or pass --device cpu.")
    threads = int(os.getenv("SLMSS_CPU_THREADS", min(4, torch.get_num_threads())))
    torch.set_num_threads(max(1, threads))
    return dict(device=requested, device_available=True, accelerator_available=requested != "cpu",
                mps_available=mps, cuda_available=cuda, torch=torch.__version__,
                gpu_name=torch.cuda.get_device_name(0) if requested == "cuda" else None)


STAGES = {
    "loading_separator": ("load_model", "正在载入 SLM-SS 模型参数。"),
    "separator_ready": ("load_model", "模型参数已载入。"),
    "preprocessing": ("preprocess", "正在归一化音频。"),
    "encoding": ("encode", "WavLM 正在提取混合语音的特征。"),
    "autoregressive": ("autoregressive", "正在逐个生成语音 token。"),
    "source_sealed": ("autoregressive", "已确定一路语音的 token 序列，开始重建波形。"),
    "autoregressive_complete": ("codec_decode", "生成结束，正在完成波形重建。"),
    "loading_codec": ("codec_decode", "正在载入 WavTokenizer。"),
    "codec_decoding": ("codec_decode", "正在重建 24 kHz 语音。"),
    "source_ready": ("codec_decode", "已完成的语音可以试听。"),
}


class Job:
    """One upload and its published outputs. Codec and decoder may report concurrently."""

    def __init__(self, root: Path, filename: str, mode: str, device: str):
        self.id = secrets.token_hex(16)
        self.folder = root / self.id
        self.source = self.folder / ("upload" + Path(filename).suffix.lower())
        self.paths = {}
        self.counts = {}
        self.lock = threading.Lock()
        self.ar_finished = False
        self.data = dict(
            id=self.id, filename=filename, mode=mode, device=device, status="queued",
            stage="queued", message="已进入推理队列。", token_count=0, source_index=1,
            beam_size=10 if mode == "research" else 1, temperature=1.0 if mode == "research" else 0.0,
            processing_window_seconds=WINDOW, input_duration_semantics="decoded_prefix_seconds",
            outputs=[], ready_source_count=0, sealed_source_count=0, sealed_sources=[],
            decoding_sources=[], streaming_supported=True, committed=False, outputs_are_partial=False,
            created_at=time.time(), updated_at=time.time(),
        )

    def snapshot(self):
        with self.lock:
            data = copy.deepcopy(self.data)
            if data["status"] == "running":
                data["elapsed_seconds"] = round(time.time() - data["started_at"], 1)
            return data

    def update(self, **kwargs):
        with self.lock:
            self.data.update(kwargs, updated_at=time.time())

    def output_path(self, name):
        path = Path(name).resolve(strict=True)
        if path.parent != self.folder or not path.is_file() or path.suffix.lower() != ".wav":
            raise ValueError("Unexpected audio output path")
        return path

    def _outputs(self, partial: bool):
        items = []
        for index in sorted(self.paths):
            url = f"/api/jobs/{self.id}/audio/{index - 1}"
            items.append(dict(index=index - 1, source_index=index, label=f"说话人 {index}",
                              url=url, download_url=url + "?download=1",
                              token_count=self.counts[index], sample_rate=24000, ready=True,
                              committed=True, partial=partial))
        return items

    def progress(self, event: dict):
        kind = event["stage"]
        if kind not in STAGES:
            return
        stage, message = STAGES[kind]
        with self.lock:
            data = self.data
            # A codec update for an earlier speaker must not reset the AR counters.
            if kind == "autoregressive_complete":
                self.ar_finished = True
            if kind in {"autoregressive", "autoregressive_complete"}:
                for key in ("token_count", "speaker_changes", "source_index", "token_tail",
                            "tokens_per_second"):
                    if key in event:
                        data[key] = event[key]
            if kind in {"source_sealed", "codec_decoding", "source_ready"}:
                index = int(event["source_index"])
                if index not in (1, 2, 3):
                    raise ValueError("Unexpected speaker index")
                data["sealed_sources"] = sorted(set(data["sealed_sources"]) | {index})
                data["sealed_source_count"] = len(data["sealed_sources"])
                decoding = set(data["decoding_sources"])
                if kind == "codec_decoding":
                    decoding.add(index)
                elif kind == "source_ready":
                    path = self.output_path(event["_output_path"])
                    self.counts[index] = int(event["source_token_count"])
                    self.paths[index] = path
                    decoding.discard(index)
                    data.update(outputs=self._outputs(True), ready_source_count=len(self.paths),
                                outputs_are_partial=True)
                data["decoding_sources"] = sorted(decoding)
            if not self.ar_finished and stage == "codec_decode":
                stage = "autoregressive"
            data.update(stage=stage, stage_detail=kind, message=message, updated_at=time.time())

    def finish(self, result: dict):
        paths = {i: self.output_path(path) for i, path in enumerate(result["outputs"], 1)}
        counts = result["speaker_token_counts"]
        if len(paths) not in (2, 3) or len(paths) != len(counts):
            raise ValueError("未能得到两路或三路完整语音，请更换录音。")
        with self.lock:
            if any(paths.get(i) != path for i, path in self.paths.items()):
                raise RuntimeError("A previously published speaker changed")
            self.paths = paths
            self.counts = dict(enumerate(counts, 1))
            self.data.update(
                status="completed", stage="complete", stage_detail="complete",
                message=f"已分离出 {len(paths)} 路语音。", outputs=self._outputs(False),
                timings=result["timings"], token_count=len(result["tokens"]),
                speaker_token_counts=counts, speaker_count=len(paths), speaker_changes=len(paths) - 1,
                input_duration=result["input_duration"], sample_rate=24000, ready_source_count=len(paths),
                sealed_source_count=len(paths), sealed_sources=list(paths), decoding_sources=[],
                committed=True, outputs_are_partial=False, completed_at=time.time(), updated_at=time.time(),
            )


class DemoServer(ThreadingHTTPServer):
    """Accept uploads concurrently, but use only one separator and KV cache at a time."""

    daemon_threads = False

    def __init__(self, host: str, port: int, device: str, root: Path):
        if host not in {"127.0.0.1", "localhost"}:
            raise ValueError("Only localhost or 127.0.0.1 is allowed.")
        self.root = root.resolve()
        self.device = select_device(device)
        self.ffmpeg = find_ffmpeg()
        self.jobs = {}
        self.jobs_lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(MAX_JOBS)
        self.runtime = None
        self.model_state = "unloaded"
        self.model_error = None
        self.model_lock = threading.Lock()
        self.last_used = self.started = self.last_cleanup = time.monotonic()
        super().__init__(("127.0.0.1", port), DemoHandler)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slmss")

    def _load(self):
        if self.runtime is None:
            if __package__:
                from .inference import SLMSSInference
            else:
                from inference import SLMSSInference

            self.model_state, self.model_error = "loading", None
            try:
                runtime = SLMSSInference(DEMO.parent, device=self.device["device"])
                runtime._ensure_loaded(None)
                self.runtime = runtime
                self.model_state = "ready"
            except Exception as exc:
                self.model_state, self.model_error = "error", str(exc)
                raise
        return self.runtime

    def preload(self):
        try:
            with self.model_lock:
                self._load()._load_codec(None)
                self.last_used = time.monotonic()
        except Exception as exc:
            self.model_state, self.model_error = "error", str(exc)
            traceback.print_exc()

    def release(self, idle=False):
        if not self.model_lock.acquire(blocking=False):
            return False
        try:
            if idle and time.monotonic() - self.last_used < RELEASE_AFTER:
                return False
            if self.runtime is not None:
                self.runtime.release_models()
                self.runtime = None
            self.model_state, self.model_error = "unloaded", None
            return True
        finally:
            self.model_lock.release()

    def run(self, job: Job):
        prepared = job.folder / "mixture-16k.wav"
        try:
            job.update(status="running", started_at=time.time(), stage="preprocess",
                       message="正在读取音频并转换为 16 kHz 单声道。")
            job.update(**prepare_audio(self.ffmpeg, job.source, prepared))
            with self.model_lock:
                if self.runtime is None:
                    job.progress({"stage": "loading_separator"})
                result = self._load().separate(
                    input_path=prepared, output_dir=job.folder, mode=job.data["mode"],
                    progress_callback=job.progress,
                )
                self.model_state, self.model_error = "ready", None
            job.finish(result)
        except Exception as exc:
            traceback.print_exc()
            job.update(status="error", stage="error", error=str(exc), message="分离中止。",
                       completed_at=time.time(), decoding_sources=[], committed=bool(job.paths),
                       partial_outputs_retained=bool(job.paths))
        finally:
            self.last_used = time.monotonic()
            self.slots.release()
            job.source.unlink(missing_ok=True)
            prepared.unlink(missing_ok=True)

    def service_actions(self):
        now = time.monotonic()
        if self.runtime is not None and RELEASE_AFTER > 0 and now - self.last_used >= RELEASE_AFTER:
            try:
                self.release(idle=True)
            except Exception as exc:
                self.last_used = now
                print(f"Cannot release the idle model: {exc}")
        if now - self.last_cleanup < 60:
            return
        self.last_cleanup = now
        cutoff = time.time() - RETAIN_FOR
        with self.jobs_lock:
            expired = [key for key, job in self.jobs.items()
                       if job.data.get("completed_at", float("inf")) < cutoff]
            for key in expired:
                self.jobs.pop(key)
        for key in expired:
            shutil.rmtree(self.root / key, ignore_errors=True)


class DemoHandler(BaseHTTPRequestHandler):
    server: DemoServer
    timeout = 30

    def log_request(self, code="-", size="-"):
        # The UI regularly polls health and active jobs.
        if self.command != "GET" or code not in (200, 206):
            super().log_request(code, size)

    def parse_request(self):
        if not super().parse_request():
            return False
        # Check Host too, so a domain resolving to loopback cannot reach the API.
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            hosts.update({"127.0.0.1", "localhost"})
        host = self.headers.get("Host", "").lower()
        origins = self.headers.get_all("Origin", [])
        site = self.headers.get("Sec-Fetch-Site", "none")
        if (host not in hosts or len(self.headers.get_all("Host", [])) != 1
                or origins not in ([], ["http://" + host]) or site not in {"same-origin", "none"}):
            self.send_error(403, "Only same-origin requests are allowed")
            return False
        if not self.path.startswith("/") or self.headers.get("Transfer-Encoding"):
            self.send_error(400)
            return False
        return True

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, value, status=200):
        data = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_file(self, path: Path | None, download_name=None):
        if not path or not path.is_file():
            return self.send_json({"error": "not_found"}, 404)
        size = path.stat().st_size
        first, last = 0, size - 1
        # Safari sends a byte-range probe before playing a WAV.
        partial = re.fullmatch(r"bytes=(\d{1,16})-(\d{0,16})", self.headers.get("Range", ""))
        if partial:
            first = int(partial[1])
            last = min(last, int(partial[2] or last))
            if first > last:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        self.send_response(206 if partial else 200)
        if partial:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        media_type = {".wav": "audio/wav", ".js": "text/javascript", ".css": "text/css"}.get(
            path.suffix, mimetypes.guess_type(path.name)[0]
        )
        self.send_header("Content-Type", media_type or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(last - first + 1))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        if self.command != "HEAD":
            with path.open("rb") as stream:
                stream.seek(first)
                self.wfile.write(stream.read(last - first + 1))

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        server = self.server
        url = urlsplit(self.path)
        if url.path == "/api/health":
            with server.jobs_lock:
                active = [job.data["updated_at"] for job in server.jobs.values()
                          if job.data["status"] in ("running", "queued")]
            return self.send_json(dict(
                status="ok", model_state=server.model_state, model_error=server.model_error,
                sample_available=SAMPLE.is_file(), uptime_seconds=round(time.monotonic() - server.started),
                active_jobs=len(active), max_inflight_jobs=MAX_JOBS,
                last_progress_age_seconds=round(time.time() - min(active), 1) if active else 0,
                **server.device,
            ))
        if url.path == "/api/sample":
            return self.send_file(SAMPLE)
        match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})(?:/audio/([0-2]))?", url.path)
        if match:
            with server.jobs_lock:
                job = server.jobs.get(match[1])
            if not job:
                return self.send_json({"error": "job_not_found"}, 404)
            if match[2] is None:
                return self.send_json(job.snapshot())
            index = int(match[2]) + 1
            with job.lock:
                path = job.paths.get(index)
            download = parse_qs(url.query).get("download") == ["1"]
            return self.send_file(path, f"slm-ss-speaker-{index}.wav" if download else None)

        try:
            relative = unquote(url.path[1:]) or "index.html"
            path = (WEB / relative).resolve(strict=True)
            path.relative_to(WEB)
        except (ValueError, OSError, RuntimeError):
            return self.send_json({"error": "not_found"}, 404)
        return self.send_file(path)

    def do_POST(self):
        server = self.server
        path = urlsplit(self.path).path
        if path == "/api/release":
            if not server.release():
                return self.send_json({"error": "inference_running", "message": "推理进行中。"}, 409)
            return self.send_json({"status": "released", "model_state": server.model_state})
        if path != "/api/separate":
            return self.send_json({"error": "not_found"}, 404)

        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not re.fullmatch("[0-9]{1,16}", lengths[0]) or int(lengths[0]) == 0:
            return self.send_json({"error": "empty_audio", "message": "请先选择音频。"}, 400)
        remaining = int(lengths[0])
        if remaining > MAX_BYTES:
            return self.send_json({"error": "audio_too_large", "message": "音频不能超过 64 MB。"}, 413)
        name = Path(unquote(self.headers.get("X-Filename", "mixture.wav"))).name
        if Path(name).suffix.lower() not in FORMATS:
            return self.send_json({"error": "unsupported_audio", "message": "不支持这种音频格式。"}, 415)
        mode = self.headers.get("X-Decoding-Mode", "research")
        if mode not in {"fast", "research"}:
            return self.send_json({"error": "invalid_mode", "message": "请选择 fast 或 research。"}, 400)
        job = Job(server.root, name, mode, server.device["device"])
        if not server.slots.acquire(blocking=False):
            return self.send_json({"error": "queue_full", "message": "推理队列已满，请稍后再试。"}, 429)
        submitted = False
        try:
            job.folder.mkdir()
            with job.source.open("xb") as stream:
                while remaining:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        return self.send_json({"error": "incomplete_upload"}, 400)
                    stream.write(chunk)
                    remaining -= len(chunk)
            initial = job.snapshot()
            with server.jobs_lock:
                server.jobs[job.id] = job
            server.worker.submit(server.run, job)
            submitted = True
        finally:
            if not submitted:
                server.slots.release()
                with server.jobs_lock:
                    server.jobs.pop(job.id, None)
                shutil.rmtree(job.folder, ignore_errors=True)
        self.send_json(initial, 202)


def serve(host="127.0.0.1", port=8000, device="auto"):
    """Serve the bundled UI and the inference API on the same loopback origin."""
    if not (WEB / "index.html").is_file():
        raise FileNotFoundError(f"Missing demo frontend: {WEB / 'index.html'}")
    with TemporaryDirectory(prefix="slmss-demo-") as tmp:
        with DemoServer(host, port, device, Path(tmp)) as server, server.worker:
            if os.getenv("SLMSS_PRELOAD") == "1":
                server.worker.submit(server.preload)
            print(f"SLM-SS ({server.device['device']}) http://127.0.0.1:{server.server_port}/", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("Stopping SLM-SS after pending jobs finish.", flush=True)
