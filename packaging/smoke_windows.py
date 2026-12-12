"""Exercise a portable bundle from an empty directory using only the Python stdlib."""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path


@contextmanager
def service(exe: Path | None, folder: Path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(exe)] if exe else [sys.executable, "-m", "latentlab"]
    env = {**os.environ, "LATENTLAB_DATA": str(folder / "data"), "HF_HUB_OFFLINE": "1",
           "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    if exe:
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
    origin = f"http://127.0.0.1:{port}"
    log = folder / "service.log"

    def request(path, payload=None, *, text=False):
        conn = HTTPConnection("127.0.0.1", port, timeout=60)
        try:
            headers = {"Origin": origin}
            body = None
            if payload is not None:
                headers.update({"Content-Type": "application/json", "X-LatentLab-Session": token})
                body = json.dumps(payload)
            conn.request("GET" if body is None else "POST", path, body=body, headers=headers)
            r = conn.getresponse()
            raw = r.read()
            if r.status != 200:
                raise RuntimeError(f"{path} HTTP {r.status}: {raw[:500]!r}")
            return raw.decode("utf-8") if text else json.loads(raw)
        finally:
            conn.close()

    with log.open("ab") as output:
        proc = subprocess.Popen(
            [*command, "--server", "--port", str(port)],
            cwd=folder if exe else Path(__file__).resolve().parents[1], env=env,
            stdout=output, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited with {proc.returncode}")
                try:
                    if request("/api/health")["ok"]:
                        break
                except OSError:
                    time.sleep(.25)
            else:
                raise TimeoutError("Server failed to start")
            token = request("/api/session")["token"]
            index = request("/", text=True)
            js = re.search(r'src="\.?(/assets/[^"]+\.js)"', index)
            script = request(js[1], text=True).strip() if js else ""
            if not script or script.startswith("<"):
                raise RuntimeError("Packaged frontend is missing")
            yield request
        except Exception:
            print(log.read_text(encoding="utf-8", errors="replace")[-3000:], file=sys.stderr)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def wait_finished(api, run):
    rid = run["spec"]["id"]
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        result = api(f"/api/runs/{rid}")
        if result["status"]["status"] == "done":
            return rid
        if result["status"]["status"] not in ("queued", "running", "stalled"):
            raise RuntimeError(f"{rid} {result['status']} {result.get('stdout_tail')}")
        time.sleep(.4)
    raise TimeoutError(f"{rid} never completed")


def verify(exe: Path | None):
    with tempfile.TemporaryDirectory(prefix="LatentLab portable ") as tmp:
        root = Path(tmp)
        with service(exe, root) as api:
            train = wait_finished(api, api("/api/runs/pytorch-train", {
                "device": "cpu", "dataset_id": "math_seq", "n_layer": 1, "n_head": 1, "d_model": 16,
                "batch_size": 2, "steps": 2, "block_size": 16, "val_samples": 8,
            }))
            probe = wait_finished(api, api("/api/runs/pytorch-probe", {
                "device": "cpu", "model_source": "char_snapshot", "snapshot_run_id": train,
                "snapshot_tag": "final", "prompt": "12+34", "max_new_tokens": 1,
            }))
            print(f"Frontend, training {train} and probe {probe} passed", flush=True)
        with service(exe, root) as api:
            frame = api(f"/api/runs/{train}/replay/compare?before=step-0&after=step-2")
            if not frame["weight_deltas"] or not frame["attention"]["delta"]:
                raise RuntimeError("Empty comparison after restart")
            matrix = api(f"/api/runs/{probe}/probe/attention?layer=0&head=0")["matrix"]
            if len(matrix) != 6 or abs(matrix[0][0] - 1.0) > 1e-5:
                raise RuntimeError("Unexpected probe result after restart")
            if len(api("/api/runs")) != 2:
                raise RuntimeError("Unexpected run count after restart")
            print("Reopen, replay, attention and history passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, help="Portable LatentLab.exe. Omit to test the source installation.")
    args = parser.parse_args()
    verify(args.exe.resolve(strict=True) if args.exe else None)
