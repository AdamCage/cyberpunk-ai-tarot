"""Coordinate the local FLUX 3 training and inference launchers on Windows."""

from contextlib import contextmanager
import msvcrt
from pathlib import Path
import socket
import subprocess


LOCK = Path(__file__).resolve().parents[1] / "output" / "flux3_gpu.lock"
GPU_PORTS = (8188, 8871)


@contextmanager
def flux3_gpu_session():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+b") as lock_file:
        lock_file.seek(0)
        try:
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise ValueError("A local FLUX 3 launcher already holds the GPU lock") from error

        # Also recognize manually started jobs outside the launchers.
        command = (
            "$ErrorActionPreference = 'Stop'; "
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" | "
            "Where-Object { "
            r"($_.CommandLine -match '(^|[\s\x22/\\])run\.py([\s\x22]|$)' -and "
            r"$_.CommandLine -match 'ai-toolkit|flux3') -or "
            r"($_.CommandLine -match '(^|[\s\x22/\\])main\.py([\s\x22]|$)' -and "
            r"$_.CommandLine -match 'ComfyUI|--windows-standalone-build|--extra-model-paths-config') -or "
            r"$_.CommandLine -match 'generate_cards_(flux3|comfyui)\.py' } | "
            "Select-Object -ExpandProperty ProcessId"
        )
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True,
            text=True,
            check=True,
        )
        pids = result.stdout.split()
        if pids:
            raise ValueError(f"GPU job already running (PID {', '.join(pids)})")
        for port in GPU_PORTS:
            with socket.socket() as connection:
                connection.settimeout(0.5)
                if connection.connect_ex(("127.0.0.1", port)) == 0:
                    raise ValueError(f"A GPU backend is already listening on port {port}")
        yield
