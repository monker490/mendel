from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from mendel.config import load_config
from mendel.hub import require_training_models

ROOT = Path(__file__).resolve().parents[2]
ACTIVE_INSTANCE_PATH = ROOT / "outputs" / "paper1" / "vast-active.json"
SKIP_OFFERS_PATH = ROOT / "outputs" / "paper1" / "vast-skip-offers.json"
VAST_CANDIDATES = [
    "vastai",
    str(
        Path.home()
        / "AppData/Local/Packages/PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0"
        / "LocalCache/local-packages/Python311/Scripts/vastai.exe"
    ),
]


def find_vastai() -> str:
    for candidate in VAST_CANDIDATES:
        if candidate == "vastai":
            found = shutil.which("vastai")
            if found:
                return found
        elif Path(candidate).exists():
            return candidate
    raise RuntimeError("vastai CLI is not installed or not on PATH")


def vast_error_is_transient(detail: str) -> bool:
    text = detail.lower()
    needles = (
        "getaddrinfo failed",
        "nameresolutionerror",
        "failed to resolve",
        "connectionerror",
        "max retries exceeded",
        "timed out",
        "temporarily unavailable",
        "connection reset",
        "network is unreachable",
    )
    if any(needle in text for needle in needles):
        return True
    return re.search(r"\b50[234]\b", text) is not None


def decode_cli_output(value: str | bytes | None) -> str:
    """Decode Vast or SSH CLI bytes without crashing on Windows code pages."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def run_vast(args: list[str], *, raw: bool = True) -> str:
    command = [find_vastai(), *args]
    if raw and "--raw" not in command:
        command.append("--raw")
    last_error: RuntimeError | None = None
    for attempt in range(6):
        completed = subprocess.run(command, capture_output=True)
        stdout = decode_cli_output(completed.stdout)
        stderr = decode_cli_output(completed.stderr)
        if completed.returncode == 0:
            return stdout
        detail = (stderr or stdout).strip()
        last_error = RuntimeError(f"vastai {' '.join(args)} failed: {detail}")
        if attempt == 5 or not vast_error_is_transient(detail):
            raise last_error
        time.sleep(min(30, 2**attempt))
    assert last_error is not None
    raise last_error


def parse_json(text: str) -> Any:
    text = text.strip()
    if not text:
        return None
    return json.loads(text)


def gpu_ram_gb(offer: dict[str, Any]) -> float:
    value = float(offer.get("gpu_ram") or 0)
    return value / 1024.0 if value > 256 else value


def offer_ok(offer: dict[str, Any], *, min_gpu_ram: float, min_disk: float) -> bool:
    return (
        gpu_ram_gb(offer) >= min_gpu_ram
        and float(offer.get("disk_space") or 0) >= min_disk
        and float(offer.get("inet_down") or 0) >= 100
        and int(offer.get("compute_cap") or 0) >= 800
        and bool(offer.get("rentable", True))
        and "CMP" not in str(offer.get("gpu_name") or "").upper()
    )


def pick_offer(
    offers: list[dict[str, Any]],
    *,
    min_gpu_ram: float,
    min_disk: float,
    exclude: set[int] | None = None,
) -> dict[str, Any]:
    skipped = exclude or set()
    eligible = [
        offer
        for offer in offers
        if offer_ok(offer, min_gpu_ram=min_gpu_ram, min_disk=min_disk)
        and int(offer.get("id") or 0) not in skipped
    ]
    if not eligible:
        raise RuntimeError("no Vast offer matched the GPU, disk, CUDA architecture, and bandwidth filters")
    eligible.sort(key=lambda offer: float(offer.get("dph_total") or offer.get("dph") or 1e9))
    return eligible[0]


def search_offers(*, min_gpu_ram: float, min_disk: float) -> list[dict[str, Any]]:
    query = (
        f"reliability>0.98 num_gpus=1 gpu_ram>={int(min_gpu_ram)} "
        f"cuda_vers>=12.1 disk_space>={int(min_disk)} rentable=True"
    )
    payload = parse_json(run_vast(["search", "offers", query, "-o", "dph", "--limit", "50"]))
    if isinstance(payload, dict):
        return list(payload.get("offers") or payload.get("results") or [])
    return list(payload or [])


def parse_ssh_url(ssh_url: str) -> tuple[str, str, str]:
    text = ssh_url.strip()
    if text.startswith("ssh://"):
        parsed = urlparse(text)
        host = parsed.hostname or ""
        port = str(parsed.port or 22)
        user = parsed.username or "root"
        return user, host, port
    parts = text.split()
    host = ""
    port = "22"
    user = "root"
    for index, part in enumerate(parts):
        if part in {"-p", "-P"} and index + 1 < len(parts):
            port = parts[index + 1]
        if "@" in part:
            user, host = part.split("@", 1)
    if not host:
        raise RuntimeError(f"could not parse Vast ssh url: {ssh_url}")
    return user, host, port


def current_git_ref() -> str:
    try:
        ref = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "main"
    if not ref or ref == "HEAD":
        return "main"
    return ref


def current_git_sha() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


def remote_ref_sha(ref: str) -> str:
    listed = subprocess.check_output(
        ["git", "ls-remote", "origin", ref],
        cwd=ROOT,
        text=True,
    ).strip()
    if not listed:
        raise RuntimeError(f"origin has no branch or tag {ref}; push it before renting a GPU")
    matches: dict[str, str] = {}
    fallback = ""
    for line in listed.splitlines():
        sha, name = line.split()[:2]
        matches[name] = sha
        if not fallback:
            fallback = sha
    for name in (f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}", ref):
        if name in matches:
            return matches[name]
    return fallback


def require_remote_ref(ref: str, *, require_head: bool) -> None:
    remote_sha = remote_ref_sha(ref)
    if require_head and remote_sha != current_git_sha():
        raise RuntimeError(
            f"local HEAD is not origin/{ref}; push this branch before renting a GPU"
        )


def ensure_ssh_key() -> Path:
    ssh_dir = Path.home() / ".ssh"
    ssh_dir.mkdir(parents=True, exist_ok=True)
    key = ssh_dir / "id_ed25519"
    pub = ssh_dir / "id_ed25519.pub"
    if not pub.exists():
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-f", str(key), "-N", "", "-q"],
            check=True,
        )
    pubkey = pub.read_text(encoding="utf-8").strip()
    keys = parse_json(run_vast(["show", "ssh-keys"])) or []
    valid = False
    for item in keys:
        registered = str(item.get("public_key") or "").strip()
        if registered == pubkey:
            valid = True
            continue
        # A previous Windows run stored the .pub path instead of the key body.
        if registered and not registered.startswith("ssh-"):
            run_vast(["delete", "ssh-key", str(item["id"])], raw=False)
    if not valid:
        run_vast(["create", "ssh-key", pubkey], raw=False)
    return key


def created_instance_id(payload: Any) -> int:
    if isinstance(payload, dict) and payload.get("new_contract") is not None:
        return int(payload["new_contract"])
    raise RuntimeError("Vast create did not return an instance id")


def instance_ids(payload: Any) -> set[int]:
    rows = payload
    if isinstance(payload, dict):
        rows = payload.get("instances") or payload.get("results") or []
        if isinstance(rows, dict):
            rows = [rows]
    ids: set[int] = set()
    if isinstance(rows, list):
        for item in rows:
            if isinstance(item, dict) and item.get("id") is not None:
                ids.add(int(item["id"]))
    return ids


def current_instance_ids() -> set[int]:
    return instance_ids(parse_json(run_vast(["show", "instances"])))


def recover_created_instance_id(payload: Any, before: set[int]) -> int:
    try:
        return created_instance_id(payload)
    except (RuntimeError, TypeError, ValueError):
        new_ids = current_instance_ids() - before
        if len(new_ids) == 1:
            recovered = next(iter(new_ids))
            print(f"recovered Vast instance id {recovered} after create", flush=True)
            return recovered
        raise


def instance_payload(payload: dict[str, Any]) -> dict[str, Any]:
    nested = payload.get("instance") or payload.get("instances")
    if isinstance(nested, dict) and "actual_status" not in payload and "status" not in payload:
        return nested
    return payload


def instance_status(payload: dict[str, Any]) -> str:
    data = instance_payload(payload)
    return str(data.get("actual_status") or data.get("status") or "")


def wait_for_instance(instance_id: int, timeout_s: int = 1200) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last: dict[str, Any] = {}
    while time.time() < deadline:
        try:
            last = parse_json(run_vast(["show", "instance", str(instance_id)])) or {}
        except RuntimeError as exc:
            if not vast_error_is_transient(str(exc)):
                raise
            print(f"instance {instance_id} status poll retry: {exc}", flush=True)
            time.sleep(15)
            continue
        status = instance_status(last)
        detail = str(instance_payload(last).get("status_msg") or "").strip().splitlines()
        suffix = f" ({detail[-1][:160]})" if detail else ""
        print(f"instance {instance_id} status: {status}{suffix}", flush=True)
        if status == "running":
            return last
        if status in {"exited", "unknown", "offline"}:
            raise RuntimeError(f"instance {instance_id} entered status {status}")
        time.sleep(15)
    raise TimeoutError(
        f"instance {instance_id} did not reach running: {instance_status(last) or 'unknown'}"
    )


def ssh_base(key: Path, user: str, host: str, port: str) -> list[str]:
    return [
        "ssh",
        "-i",
        str(key),
        "-p",
        port,
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=20",
        "-o",
        "UserKnownHostsFile=" + str(Path.home() / ".ssh" / "known_hosts"),
        f"{user}@{host}",
    ]


def require_remote_hub(key: Path, user: str, host: str, port: str) -> None:
    """Fail before training if the GPU machine cannot reach Hugging Face."""
    probe = (
        "python - <<'PY'\n"
        "import urllib.error\n"
        "import urllib.request\n"
        "urls = [\n"
        "    'https://huggingface.co',\n"
        "    'https://datasets-server.huggingface.co/rows?dataset=metmuseum/openaccess"
        "&config=default&split=train&offset=0&length=1',\n"
        "]\n"
        "ok = True\n"
        "for url in urls:\n"
        "    try:\n"
        "        urllib.request.urlopen(url, timeout=30)\n"
        "    except urllib.error.HTTPError:\n"
        "        pass\n"
        "    except Exception as exc:\n"
        "        print('HUB_FAIL', url, exc)\n"
        "        ok = False\n"
        "        break\n"
        "print('HUB_OK' if ok else 'HUB_BAD')\n"
        "PY"
    )
    try:
        output = ssh_capture(key, user, host, port, probe, retries=3)
    except RuntimeError as exc:
        raise RuntimeError(f"GPU machine cannot reach Hugging Face: {exc}") from exc
    if "HUB_OK" not in output:
        raise RuntimeError("GPU machine cannot reach Hugging Face")


def wait_for_ssh(
    key: Path,
    user: str,
    host: str,
    port: str,
    timeout_s: int = 600,
    instance_id: int | None = None,
) -> None:
    deadline = time.time() + timeout_s
    last_error = ""
    while time.time() < deadline:
        if instance_id is not None:
            try:
                status = instance_status(
                    parse_json(run_vast(["show", "instance", str(instance_id)])) or {}
                )
            except RuntimeError as exc:
                if not vast_error_is_transient(str(exc)):
                    raise
                print(f"ssh wait status poll retry: {exc}", flush=True)
                time.sleep(10)
                continue
            if status in {"exited", "unknown", "offline"}:
                raise RuntimeError(f"instance {instance_id} entered status {status} before SSH was ready")
        probe = subprocess.run(
            [*ssh_base(key, user, host, port), "echo", "ssh-ok"],
            capture_output=True,
        )
        stdout = decode_cli_output(probe.stdout)
        stderr = decode_cli_output(probe.stderr)
        if probe.returncode == 0 and "ssh-ok" in stdout:
            return
        last_error = (stderr or stdout).strip()
        if last_error:
            print(f"ssh not ready yet: {last_error.splitlines()[-1]}", flush=True)
        time.sleep(10)
    raise TimeoutError(f"ssh did not become ready for {user}@{host}:{port}: {last_error}")


def hf_token() -> str:
    try:
        from huggingface_hub import get_token
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required to upload results") from exc
    token = get_token()
    if not token:
        raise RuntimeError("Hugging Face login missing. Run: python -c \"from huggingface_hub import login; login()\"")
    return token


def remote_env_file(args: Any) -> str:
    pairs = {
        "HF_TOKEN": hf_token(),
        "MENDEL_HUB_REPO": args.hub_repo,
        "MENDEL_DEBUG": "1" if args.debug else "0",
        "MENDEL_MAX_STEPS": "" if args.max_steps is None else str(args.max_steps),
        "MENDEL_SKIP_CYCLE": "1" if args.skip_cycle else "0",
        "MENDEL_SKIP_JUDGE": "1" if args.skip_judge else "0",
        "MENDEL_EVAL_ONLY": "1" if bool(getattr(args, "eval_only", False)) else "0",
        "MENDEL_CONFIG": args.config,
    }
    return "".join(f"export {key}={shlex.quote(value)}\n" for key, value in pairs.items())


def ssh_payload(stdin: str | None) -> bytes | None:
    # Send raw UTF-8 so Windows does not rewrite Unix newlines as CRLF.
    return None if stdin is None else stdin.replace("\r\n", "\n").encode("utf-8")


def ssh_run(
    key: Path,
    user: str,
    host: str,
    port: str,
    remote: str,
    *,
    stdin: str | None = None,
    retries: int = 1,
) -> None:
    last_error: Exception | None = None
    for attempt in range(max(retries, 1)):
        try:
            subprocess.run(
                [*ssh_base(key, user, host, port), remote],
                check=True,
                input=ssh_payload(stdin),
            )
            return
        except subprocess.CalledProcessError as exc:
            last_error = exc
            if attempt + 1 >= max(retries, 1):
                break
            time.sleep(5)
    assert last_error is not None
    raise last_error


def ssh_capture_bytes(
    key: Path,
    user: str,
    host: str,
    port: str,
    remote: str,
    *,
    retries: int = 8,
) -> bytes:
    last_error = ""
    for _attempt in range(retries):
        completed = subprocess.run(
            [*ssh_base(key, user, host, port), remote],
            capture_output=True,
        )
        if completed.returncode == 0:
            stdout = completed.stdout or b""
            return stdout if isinstance(stdout, bytes) else str(stdout).encode("utf-8")
        stderr = completed.stderr or b""
        last_error = stderr.decode("utf-8", "replace") if isinstance(stderr, bytes) else str(stderr)
        time.sleep(5)
    raise RuntimeError(f"ssh command failed after retries: {last_error.strip()}")


def ssh_capture(
    key: Path,
    user: str,
    host: str,
    port: str,
    remote: str,
    *,
    retries: int = 8,
) -> str:
    return ssh_capture_bytes(
        key, user, host, port, remote, retries=retries
    ).decode("utf-8", "replace")


def job_min_disk_gb(args: Any) -> float:
    """Debug keeps the previous disk request. A full image set needs more room."""
    if not bool(getattr(args, "debug", True)):
        return 200.0
    return 100.0 if not bool(args.skip_cycle) else 80.0


def remote_job_timeout_s(args: Any) -> int:
    """Smoke jobs get 3 hours. Longer debug runs scale with max steps.

    Debug CycleCap runs get a day. A full unique-image run gets three days,
    because listing, download, and full validation do not fit in 24 hours.
    """
    if not bool(args.debug):
        return 72 * 3600
    if bool(args.skip_cycle) and bool(args.skip_judge):
        steps = int(getattr(args, "max_steps", None) or 8)
        # 30 minutes of setup plus 3 minutes per GRPO step, with a 3 hour floor.
        scaled = 30 * 60 + steps * 3 * 60
        return max(3 * 3600, scaled)
    return 24 * 3600


def run_remote_job(key: Path, user: str, host: str, port: str, args: Any) -> None:
    repo = shlex.quote(args.repo)
    ref = shlex.quote(args.ref)
    clone = (
        "set -euo pipefail; "
        "mkdir -p /workspace; "
        "if ! command -v git >/dev/null; then apt-get update && apt-get install -y git; fi; "
        f"rm -rf /workspace/mendel; git clone --depth 1 --branch {ref} {repo} /workspace/mendel"
    )
    print("cloning repo onto the GPU machine", flush=True)
    ssh_run(key, user, host, port, clone, retries=6)
    print("sending job environment without printing secrets", flush=True)
    ssh_run(
        key,
        user,
        host,
        port,
        "umask 077; cat > /workspace/job.env",
        stdin=remote_env_file(args),
        retries=6,
    )
    print("starting remote training job", flush=True)
    start = (
        "set -euo pipefail; sed -i 's/\\r$//' /workspace/job.env; "
        "mkdir -p /workspace/job; "
        "nohup bash -lc 'set -a; source /workspace/job.env; set +a; "
        "bash /workspace/mendel/scripts/gpu_job.sh; status=$?; "
        "rm -f /workspace/job.env; echo $status > /workspace/job/EXIT; exit $status' "
        ">/workspace/job/nohup.out 2>&1 & echo $! > /workspace/job/pid"
    )
    try:
        ssh_run(key, user, host, port, start)
    except subprocess.CalledProcessError:
        try:
            started = ssh_capture(
                key,
                user,
                host,
                port,
                "if [ -f /workspace/job/pid ]; then echo STARTED; else echo MISSING; fi",
            ).strip()
        except RuntimeError:
            print("ssh still down after start; waiting in case the remote job launched", flush=True)
        else:
            if started != "STARTED":
                raise
            print("ssh dropped after the remote job started; waiting for it to finish", flush=True)
    wait_for_remote_job(key, user, host, port, timeout_s=remote_job_timeout_s(args))


def remote_job_log_size(key: Path, user: str, host: str, port: str) -> int:
    text = ssh_capture(
        key,
        user,
        host,
        port,
        "if [ -f /workspace/job/run.log ]; then wc -c < /workspace/job/run.log; else echo 0; fi",
    )
    return int((text or "0").strip() or "0")


def pull_remote_job_log(
    key: Path,
    user: str,
    host: str,
    port: str,
    seen: int,
) -> int:
    """Print unread remote run.log bytes and return the new byte offset."""
    size = remote_job_log_size(key, user, host, port)
    if size < seen:
        # The remote log was truncated or replaced; stream it again from the start.
        seen = 0
    if size <= seen:
        return seen
    chunk = ssh_capture_bytes(
        key,
        user,
        host,
        port,
        f"tail -c +{seen + 1} /workspace/job/run.log 2>/dev/null || true",
    )
    if chunk:
        print(chunk.decode("utf-8", "replace"), end="", flush=True)
        seen += len(chunk)
    return seen


def wait_for_remote_job(
    key: Path,
    user: str,
    host: str,
    port: str,
    *,
    timeout_s: int = 10800,
) -> None:
    seen = 0
    started = time.time()
    deadline = started + timeout_s
    while time.time() < deadline:
        try:
            seen = pull_remote_job_log(key, user, host, port, seen)
            status = ssh_capture(
                key,
                user,
                host,
                port,
                "if [ -f /workspace/job/DONE ]; then echo DONE; "
                "elif [ -f /workspace/job/pid ] && kill -0 \"$(cat /workspace/job/pid)\" 2>/dev/null; then echo RUNNING; "
                "elif [ -f /workspace/job/EXIT ]; then echo EXIT:$(cat /workspace/job/EXIT); "
                "elif [ -f /workspace/job/pid ]; then echo FAILED; "
                "else echo STARTING; fi",
            ).strip()
            finished = status in {"DONE", "EXIT:0"} or status == "FAILED" or (
                status.startswith("EXIT:") and status != "EXIT:0"
            )
            if finished:
                seen = pull_remote_job_log(key, user, host, port, seen)
        except (RuntimeError, ValueError) as exc:
            print(f"ssh poll retry: {exc}", flush=True)
            time.sleep(10)
            continue
        if status == "DONE":
            return
        if status == "FAILED" or (status.startswith("EXIT:") and status != "EXIT:0"):
            raise RuntimeError(f"remote training job failed: {status}")
        if status == "EXIT:0":
            return
        if status == "STARTING" and time.time() - started > 180:
            raise RuntimeError("remote training job never wrote a pid")
        time.sleep(15)
    raise TimeoutError("remote training job did not finish before the timeout")


def scp_base(key: Path, port: str) -> list[str]:
    return [
        "scp",
        "-i",
        str(key),
        "-P",
        port,
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=20",
        "-r",
    ]


TRAIN_REMOTE_DIR = "/workspace/mendel/outputs/paper1/train"
JOB_REMOTE_DIR = "/workspace/job"
COPY_CHUNK_SIZE = 16 * 1024


def parse_remote_train_listing(text: str) -> dict[str, int] | None:
    """Parse `find -printf '%s %P\\n'` output. None means the listing was unusable."""
    stripped = text.strip()
    if not stripped or stripped == "MISSING":
        return {}
    files: dict[str, int] = {}
    for line in stripped.splitlines():
        if not line.strip():
            continue
        size_text, separator, relative = line.partition(" ")
        if not separator or not relative or not size_text.isdigit():
            return None
        files[relative.replace("\\", "/")] = int(size_text)
    return files


def remote_train_files(
    key: Path,
    user: str,
    host: str,
    port: str,
) -> dict[str, int] | None:
    """Return remote training file sizes, or None if SSH cannot list them."""
    try:
        text = ssh_capture(
            key,
            user,
            host,
            port,
            f"if [ -d {TRAIN_REMOTE_DIR} ]; then cd {TRAIN_REMOTE_DIR} && "
            "find . -type f -printf '%s %P\\n'; else echo MISSING; fi",
        )
    except RuntimeError:
        return None
    return parse_remote_train_listing(text)


def local_train_matches(local_dir: Path, files: dict[str, int]) -> bool:
    metrics_size = int(files.get("metrics.jsonl") or 0)
    if metrics_size <= 0:
        return False
    for relative, size in files.items():
        path = local_dir / relative
        if not path.is_file() or path.stat().st_size != int(size):
            return False
    return True


def scp_with_retries(
    key: Path,
    port: str,
    src: str,
    dst: Path,
    *,
    attempts: int = 8,
) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    for attempt in range(max(attempts, 1)):
        completed = subprocess.run(
            [*scp_base(key, port), src, str(dst)],
            capture_output=True,
        )
        if completed.returncode == 0:
            return ""
        last_error = (
            decode_cli_output(completed.stderr) or decode_cli_output(completed.stdout)
        ).strip()
        if attempt + 1 < max(attempts, 1):
            time.sleep(8)
    return last_error or "scp failed"


def remote_file_chunk_command(remote_path: str, offset: int, size: int) -> str:
    """Read a byte range on the GPU machine without a large SSH transfer."""
    reader = (
        "import sys; "
        "handle = open(sys.argv[1], 'rb'); "
        "handle.seek(int(sys.argv[2])); "
        "sys.stdout.buffer.write(handle.read(int(sys.argv[3])))"
    )
    return (
        "python -c "
        + shlex.quote(reader)
        + " "
        + shlex.quote(remote_path)
        + f" {int(offset)} {int(size)}"
    )


def copy_remote_file_chunked(
    key: Path,
    user: str,
    host: str,
    port: str,
    remote_path: str,
    dest: Path,
    expected: int,
) -> None:
    """Copy one remote file in small SSH chunks so a reset cannot truncate it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == int(expected):
        return
    if int(expected) == 0:
        dest.write_bytes(b"")
        return
    partial = dest.with_name(dest.name + ".part")
    with partial.open("wb") as handle:
        offset = 0
        while offset < int(expected):
            size = min(COPY_CHUNK_SIZE, int(expected) - offset)
            chunk: bytes | None = None
            last_error = ""
            for _attempt in range(10):
                try:
                    data = ssh_capture_bytes(
                        key,
                        user,
                        host,
                        port,
                        remote_file_chunk_command(remote_path, offset, size),
                        retries=2,
                    )
                    if len(data) == size:
                        chunk = data
                        break
                    last_error = f"got {len(data)} bytes, expected {size}"
                except RuntimeError as exc:
                    last_error = str(exc)
                time.sleep(3)
            if chunk is None:
                raise RuntimeError(
                    f"could not read {remote_path} at {offset}: {last_error}"
                )
            handle.write(chunk)
            offset += size
    if partial.stat().st_size != int(expected):
        raise RuntimeError(
            f"assembled {dest} has {partial.stat().st_size} bytes, expected {expected}"
        )
    partial.replace(dest)


def copy_listed_files_chunked(
    files: dict[str, int],
    remote_root: str,
    local_root: Path,
    *,
    key: Path,
    user: str,
    host: str,
    port: str,
) -> None:
    for relative, size in sorted(files.items()):
        copy_remote_file_chunked(
            key,
            user,
            host,
            port,
            f"{remote_root}/{relative}",
            local_root / relative,
            int(size),
        )


def remote_job_files(
    key: Path,
    user: str,
    host: str,
    port: str,
) -> dict[str, int] | None:
    try:
        text = ssh_capture(
            key,
            user,
            host,
            port,
            f"if [ -d {JOB_REMOTE_DIR} ]; then cd {JOB_REMOTE_DIR} && "
            "find . -type f -printf '%s %P\\n'; else echo MISSING; fi",
        )
    except RuntimeError:
        return None
    return parse_remote_train_listing(text)


def local_job_matches(local_dir: Path, files: dict[str, int]) -> bool:
    job_dir = local_dir / "job"
    for relative, size in files.items():
        path = job_dir / relative
        if not path.is_file() or path.stat().st_size != int(size):
            return False
    return True


def copy_remote_job_logs(
    local_dir: Path,
    *,
    key: Path,
    user: str,
    host: str,
    port: str,
) -> str:
    """Copy /workspace/job into local_dir/job without nesting on recopy."""
    job_dir = local_dir / "job"
    job_dir.mkdir(parents=True, exist_ok=True)
    nested = job_dir / "job"
    if nested.is_dir() and not nested.is_symlink():
        shutil.rmtree(nested)
    error = scp_with_retries(
        key,
        port,
        f"{user}@{host}:{JOB_REMOTE_DIR}/.",
        job_dir,
    )
    remote_files = remote_job_files(key, user, host, port)
    if remote_files is not None and local_job_matches(local_dir, remote_files):
        return ""
    if remote_files:
        try:
            copy_listed_files_chunked(
                remote_files,
                JOB_REMOTE_DIR,
                job_dir,
                key=key,
                user=user,
                host=host,
                port=port,
            )
        except RuntimeError as exc:
            return str(exc)
        if local_job_matches(local_dir, remote_files):
            return ""
    return error or "copied job files did not match the GPU machine"


def copy_results(
    instance_id: int,
    local_dir: Path,
    *,
    key: Path,
    user: str,
    host: str,
    port: str,
) -> bool:
    local_dir.mkdir(parents=True, exist_ok=True)
    train_src = f"{user}@{host}:{TRAIN_REMOTE_DIR}/."
    train_copied = False
    last_error = ""
    attempts = 8
    remote_files: dict[str, int] | None = None
    for attempt in range(attempts):
        last_error = scp_with_retries(key, port, train_src, local_dir, attempts=1)
        remote_files = remote_train_files(key, user, host, port)
        if remote_files is not None and local_train_matches(local_dir, remote_files):
            train_copied = True
            last_error = ""
            break
        if not last_error:
            last_error = "copied training files did not match the GPU machine"
        if attempt + 1 < attempts:
            time.sleep(8)
    if not train_copied:
        remote_files = remote_files or remote_train_files(key, user, host, port)
        if remote_files:
            print("scp copy was incomplete; retrying with chunked SSH reads", flush=True)
            try:
                copy_listed_files_chunked(
                    remote_files,
                    TRAIN_REMOTE_DIR,
                    local_dir,
                    key=key,
                    user=user,
                    host=host,
                    port=port,
                )
            except RuntimeError as exc:
                last_error = str(exc)
            else:
                if local_train_matches(local_dir, remote_files):
                    train_copied = True
                    last_error = ""
    if last_error:
        print(f"copy failed for {train_src}: {last_error}", flush=True)
    job_error = copy_remote_job_logs(
        local_dir,
        key=key,
        user=user,
        host=host,
        port=port,
    )
    if job_error:
        print(f"copy failed for {user}@{host}:/workspace/job: {job_error}", flush=True)
    return train_copied


def local_failed_without_results(local_dir: Path) -> bool:
    """True when copied job logs show a finished failure and no training metrics."""
    if (local_dir / "metrics.jsonl").exists():
        return False
    job_dir = local_dir / "job"
    if (job_dir / "DONE").exists():
        return False
    exit_path = job_dir / "EXIT"
    if not exit_path.exists():
        return False
    return exit_path.read_text(encoding="utf-8", errors="replace").strip() not in {"", "0"}


def remote_has_results(key: Path, user: str, host: str, port: str) -> bool | None:
    """True if the GPU machine wrote training outputs. None if SSH cannot check."""
    try:
        status = ssh_capture(
            key,
            user,
            host,
            port,
            "if [ -f /workspace/job/DONE ] || [ -f /workspace/mendel/outputs/paper1/train/metrics.jsonl ]; "
            "then echo YES; else echo NO; fi",
        ).strip()
    except RuntimeError:
        return None
    return status == "YES"


def write_active_instance(instance_id: int) -> None:
    ACTIVE_INSTANCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_INSTANCE_PATH.write_text(
        json.dumps({"instance_id": int(instance_id)}),
        encoding="utf-8",
    )


def clear_active_instance(instance_id: int | None = None) -> None:
    if not ACTIVE_INSTANCE_PATH.exists():
        return
    if instance_id is not None:
        try:
            saved = json.loads(ACTIVE_INSTANCE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            saved = {}
        if int(saved.get("instance_id") or 0) != int(instance_id):
            return
    ACTIVE_INSTANCE_PATH.unlink()


def read_skipped_offers() -> set[int]:
    if not SKIP_OFFERS_PATH.exists():
        return set()
    try:
        payload = json.loads(SKIP_OFFERS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return set()
    return {int(item) for item in payload if int(item)}


def write_skipped_offers(offer_ids: set[int]) -> None:
    SKIP_OFFERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SKIP_OFFERS_PATH.write_text(json.dumps(sorted(offer_ids)), encoding="utf-8")


def read_active_instance_id() -> int | None:
    if not ACTIVE_INSTANCE_PATH.exists():
        return None
    try:
        saved = json.loads(ACTIVE_INSTANCE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    instance_id = int(saved.get("instance_id") or 0)
    return instance_id or None


def refuse_if_active_instance() -> None:
    instance_id = read_active_instance_id()
    if instance_id is None:
        return
    live = current_instance_ids()
    if instance_id in live:
        raise RuntimeError(
            f"Vast instance {instance_id} is still rented from an earlier run. "
            "Run python -m mendel vast-cleanup --yes before renting another GPU."
        )
    clear_active_instance(instance_id)


def run_vast_cleanup(args: Any) -> dict[str, Any]:
    instance_id = read_active_instance_id()
    plan = {"instance_id": instance_id, "dry_run": not bool(getattr(args, "yes", False))}
    print(json.dumps(plan, indent=2), flush=True)
    if instance_id is None:
        print("no saved Vast instance to clean up")
        return plan
    live = current_instance_ids()
    if instance_id not in live:
        clear_active_instance(instance_id)
        print(f"instance {instance_id} is already gone")
        return plan
    if not getattr(args, "yes", False):
        print("dry run only. Re-run with --yes to copy any finished results and destroy the instance.")
        return plan
    key = ensure_ssh_key()
    local_dir = ROOT / "outputs" / "paper1" / f"vast-{instance_id}"
    try:
        ssh_url = run_vast(["ssh-url", str(instance_id)], raw=False).strip()
        user, host, port = parse_ssh_url(ssh_url)
        copied = copy_results(instance_id, local_dir, key=key, user=user, host=host, port=port)
        if copied:
            print(f"copied results to {local_dir}", flush=True)
        else:
            has_results = remote_has_results(key, user, host, port)
            if has_results is not False:
                write_active_instance(instance_id)
                raise RuntimeError(
                    f"could not copy results from instance {instance_id}; instance was kept"
                )
    except RuntimeError:
        if instance_id in current_instance_ids() and not (local_dir / "metrics.jsonl").exists():
            raise
    destroy_instance(instance_id)
    plan["destroyed"] = True
    plan["local_results"] = str(local_dir)
    return plan


def destroy_instance(instance_id: int) -> None:
    print(f"destroying instance {instance_id}", flush=True)
    try:
        run_vast(["destroy", "instance", str(instance_id), "-y"], raw=False)
    except RuntimeError as exc:
        if "not found" not in str(exc).lower():
            raise
    clear_active_instance(instance_id)


def run_vast_train(args: Any) -> dict[str, Any]:
    if not args.ref:
        args.ref = current_git_ref()
    if args.yes:
        require_remote_ref(str(args.ref), require_head=str(args.ref) == current_git_ref())
        refuse_if_active_instance()
    require_training_models(
        load_config(args.config),
        debug=bool(args.debug),
        skip_cycle=bool(args.skip_cycle),
        skip_judge=bool(args.skip_judge),
    )
    needs_large_gpu = (not args.debug) or (not args.skip_cycle) or (not args.skip_judge)
    # CycleCap keeps SD3 and DreamSim resident, and the judge keeps a 7B VLM resident.
    min_gpu_ram = 64.0 if needs_large_gpu else 24.0
    if bool(getattr(args, "eval_only", False)):
        # The untrained 8B baseline was asked to use an 80 GB card.
        min_gpu_ram = 80.0
    min_disk = job_min_disk_gb(args)
    offers = search_offers(min_gpu_ram=min_gpu_ram, min_disk=min_disk)
    offer = pick_offer(offers, min_gpu_ram=min_gpu_ram, min_disk=min_disk)
    plan = {
        "offer_id": offer.get("id"),
        "gpu_name": offer.get("gpu_name"),
        "gpu_ram_gb": gpu_ram_gb(offer),
        "dph_total": offer.get("dph_total"),
        "geolocation": offer.get("geolocation"),
        "hub_repo": args.hub_repo,
        "ref": args.ref,
        "debug": args.debug,
        "dataset": "pilot" if args.debug else "full",
        "disk_gb": min_disk,
        "timeout_s": remote_job_timeout_s(args),
        "max_steps": args.max_steps,
        "max_steps_rule": (
            "explicit"
            if args.max_steps is not None
            else "one epoch of the train split"
        ),
        "skip_cycle": args.skip_cycle,
        "skip_judge": args.skip_judge,
        "eval_only": bool(getattr(args, "eval_only", False)),
        "dry_run": not args.yes,
    }
    if not args.yes:
        print(json.dumps(plan, indent=2), flush=True)
        print("dry run only. Re-run with --yes to rent the GPU, train, store results, and destroy the instance.")
        return plan

    key = ensure_ssh_key()
    instance_id: int | None = None
    local_dir: Path | None = None
    job_error: Exception | None = None
    user = host = port = ""
    copied = False
    ssh_ready = False
    keep_for_copy = False
    skipped_offers = read_skipped_offers()
    boot_error: Exception | None = None
    for _attempt in range(3):
        offer = pick_offer(
            offers,
            min_gpu_ram=min_gpu_ram,
            min_disk=min_disk,
            exclude=skipped_offers,
        )
        plan.update(
            {
                "offer_id": offer.get("id"),
                "gpu_name": offer.get("gpu_name"),
                "gpu_ram_gb": gpu_ram_gb(offer),
                "dph_total": offer.get("dph_total"),
                "geolocation": offer.get("geolocation"),
            }
        )
        print(json.dumps(plan, indent=2), flush=True)
        before_ids = current_instance_ids()
        try:
            created: Any = None
            create_error: Exception | None = None
            try:
                created = parse_json(
                    run_vast(
                        [
                            "create",
                            "instance",
                            str(offer["id"]),
                            "--image",
                            "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime",
                            "--disk",
                            str(int(min_disk)),
                            "--ssh",
                            "--direct",
                        ]
                    )
                )
            except Exception as exc:
                create_error = exc
            try:
                instance_id = recover_created_instance_id(created, before_ids)
            except Exception:
                if create_error is not None:
                    raise create_error
                raise
            local_dir = ROOT / "outputs" / "paper1" / f"vast-{instance_id}"
            write_active_instance(instance_id)
            print(f"rented Vast instance {instance_id}", flush=True)
            wait_for_instance(instance_id)
            ssh_url = run_vast(["ssh-url", str(instance_id)], raw=False).strip()
            user, host, port = parse_ssh_url(ssh_url)
            wait_for_ssh(key, user, host, port, instance_id=instance_id)
            require_remote_hub(key, user, host, port)
            ssh_ready = True
            boot_error = None
            break
        except Exception as exc:
            boot_error = exc
            print(f"offer {offer.get('id')} failed before training: {exc}", flush=True)
            skipped_offers.add(int(offer.get("id") or 0))
            write_skipped_offers(skipped_offers)
            if instance_id is not None:
                destroy_instance(instance_id)
            instance_id = None
            local_dir = None
            ssh_ready = False
    if not ssh_ready:
        raise boot_error or RuntimeError("no Vast offer accepted SSH")
    try:
        run_remote_job(key, user, host, port, args)
    except Exception as exc:
        job_error = exc
        print(f"job failed: {exc}", flush=True)
    finally:
        if instance_id is not None and ssh_ready and local_dir is not None:
            copied = copy_results(instance_id, local_dir, key=key, user=user, host=host, port=port)
            if copied:
                print(f"copied results to {local_dir}", flush=True)
            if not copied:
                if local_failed_without_results(local_dir):
                    keep_for_copy = False
                else:
                    has_results = remote_has_results(key, user, host, port)
                    keep_for_copy = has_results is not False
                if keep_for_copy:
                    print(
                        f"keeping instance {instance_id} because result copy failed; "
                        "copy the files, then destroy the instance",
                        flush=True,
                    )
                    if job_error is None:
                        job_error = RuntimeError(
                            f"could not copy results from instance {instance_id}; instance was kept"
                        )
        if instance_id is not None and not args.keep_instance and not keep_for_copy:
            destroy_instance(instance_id)
        elif instance_id is not None and keep_for_copy:
            write_active_instance(instance_id)
    if instance_id is not None:
        plan["instance_id"] = instance_id
    if local_dir is not None:
        plan["local_results"] = str(local_dir)
    if job_error is not None:
        raise job_error
    return plan
