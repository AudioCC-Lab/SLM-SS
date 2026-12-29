"""In-memory tests of the local upload API. No checkpoints or open ports required."""

from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

if __package__:
    from .backend import server
else:
    from backend import server


class ServerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def request(self, path, headers="", method="GET", host="127.0.0.1:8000", body=b"", app=None):
        """Supply the request on an in-memory stream instead of opening a listener."""
        source = f"{method} {path} HTTP/1.1\r\nHost: {host}\r\n{headers}\r\n".encode() + body
        response = BytesIO()
        conn = SimpleNamespace(makefile=lambda *args: BytesIO(source),
                               sendall=response.write, settimeout=lambda value: None)
        with patch.object(server.DemoHandler, "log_message"):
            server.DemoHandler(conn, ("127.0.0.1", 1234), app or SimpleNamespace(server_port=8000))
        head, data = response.getvalue().split(b"\r\n\r\n", 1)
        return int(head.split()[1]), head, data

    def test_loopback_and_same_origin(self):
        with self.assertRaises(ValueError):
            server.DemoServer("0.0.0.0", 8000, "cpu", self.root)
        self.assertEqual(self.request("/api/sample", host="other.example:8000")[0], 403)
        self.assertEqual(self.request("/api/release", "Origin: http://localhost:8001\r\n", "POST")[0], 403)
        self.assertEqual(self.request("/api/sample", "Sec-Fetch-Site: cross-site\r\n")[0], 403)
        self.assertEqual(self.request("/%2e%2e/backend/server.py")[0], 404)
        status, headers, body = self.request("/api/sample", "Range: bytes=0-3\r\n")
        self.assertEqual((status, body), (206, b"RIFF"))
        self.assertIn(b"Content-Range: bytes 0-3/", headers)
        self.assertNotIn(b"Access-Control-Allow-Origin", headers)

    def test_rejected_uploads(self):
        path = "/api/separate"
        self.assertEqual(self.request(path, method="POST")[0], 400)
        self.assertEqual(self.request(path, "Content-Length: 67108865\r\n", "POST")[0], 413)
        headers = "Content-Length: 1\r\nX-Filename: bad.sh\r\n"
        self.assertEqual(self.request(path, headers, "POST")[0], 415)

    def test_published_outputs(self):
        job = server.Job(self.root, "mixture.wav", "research", "cpu")
        job.folder.mkdir()
        job.update(status="running", started_at=server.time.time())
        job.progress(dict(stage="autoregressive", token_count=224, speaker_changes=1))
        job.progress(dict(stage="source_sealed", source_index=1))
        job.progress(dict(stage="codec_decoding", source_index=1))
        out = job.folder / "one.wav"
        out.write_bytes(b"test")
        event = dict(stage="source_ready", source_index=1, source_token_count=220, _output_path=out)
        with self.assertRaises(ValueError):
            job.progress(dict(event, _output_path=server.SAMPLE))
        job.progress(event)
        data = job.snapshot()
        self.assertEqual(data["token_count"], 224)
        self.assertEqual(data["stage"], "autoregressive")
        self.assertEqual(data["decoding_sources"], [])
        self.assertTrue(data["outputs"][0]["partial"])
        self.assertNotIn(str(self.root), json.dumps(data))
        final = job.folder / "two.wav"
        final.write_bytes(b"test2")
        job.finish(dict(outputs=[out, final], speaker_token_counts=[220, 13],
                        tokens=list(range(234)), timings={"total": 1.0}, input_duration=3.0))
        self.assertEqual(job.snapshot()["status"], "completed")
        self.assertFalse(job.snapshot()["outputs"][0]["partial"])
        self.assertEqual(len(job.snapshot()["outputs"]), 2)

    def test_queue_download_and_cleanup(self):
        def separate(input_path, output_dir, mode, progress_callback):
            self.assertTrue(input_path.is_file())
            self.assertEqual(mode, "research")
            paths = []
            for index in (1, 2):
                path = output_dir / f"speaker_{index}.wav"
                path.write_bytes(f"audio{index}".encode())
                paths.append(path)
                progress_callback(dict(stage="source_ready", source_index=index,
                                       source_token_count=20, _output_path=path))
            return dict(outputs=paths, speaker_token_counts=[20, 20], tokens=list(range(41)),
                        timings={"total": 0.2}, input_duration=8.845)

        jobs = {}
        queued = []
        app = SimpleNamespace(
            server_port=8000, root=self.root, device={"device": "cpu"}, ffmpeg=server.find_ffmpeg(),
            model_lock=threading.Lock(), jobs_lock=threading.Lock(), slots=threading.BoundedSemaphore(1),
            jobs=jobs, worker=SimpleNamespace(submit=lambda run, job: queued.append(job)),
            runtime=SimpleNamespace(separate=separate), run=None,
        )
        app._load = lambda: app.runtime
        audio = server.SAMPLE.read_bytes()
        headers = f"Content-Length: {len(audio)}\r\nX-Filename: %2E%2E%2Finput.wav\r\n"
        upload = ("/api/separate", headers, "POST")
        status, _, body = self.request(*upload, body=audio, app=app)
        self.assertEqual(status, 202)
        self.assertEqual(self.request(*upload, body=audio, app=app)[0], 429)
        job = queued.pop()
        self.assertEqual(job.source.parent, self.root / json.loads(body)["id"])
        server.DemoServer.run(app, job)
        self.assertFalse(job.source.exists())
        self.assertFalse((job.folder / "mixture-16k.wav").exists())
        data = json.loads(self.request(f"/api/jobs/{job.id}", app=app)[2])
        self.assertEqual(data["status"], "completed")
        url = data["outputs"][1]["download_url"]
        code, headers, payload = self.request(url, app=app)
        self.assertEqual((code, payload), (200, b"audio2"))
        self.assertIn(b"Content-Disposition: attachment", headers)
        self.assertTrue(app.slots.acquire(blocking=False))

    def test_audio_window(self):
        source, target = self.root / "in.wav", self.root / "out.wav"
        ffmpeg = server.find_ffmpeg()
        sf.write(source, np.full((21 * 8000, 2), 0.01), 8000)
        self.assertTrue(server.prepare_audio(ffmpeg, source, target)["input_may_be_truncated"])
        samples, rate = sf.read(target)
        self.assertEqual((samples.shape, rate), ((320000,), 16000))
        for audio in [np.ones(8000), np.zeros(24000)]:
            sf.write(source, audio, 8000)
            with self.assertRaises(ValueError):
                server.prepare_audio(ffmpeg, source, target)


if __name__ == "__main__":
    unittest.main()
