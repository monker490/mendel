import subprocess
from pathlib import Path

from types import SimpleNamespace

from mendel.vast_job import (
    clear_active_instance,
    created_instance_id,
    current_git_ref,
    instance_ids,
    recover_created_instance_id,
    refuse_if_active_instance,
    write_active_instance,
    gpu_ram_gb,
    instance_payload,
    instance_status,
    local_failed_without_results,
    local_train_matches,
    offer_ok,
    copy_results,
    copy_remote_file_chunked,
    decode_cli_output,
    job_min_disk_gb,
    parse_remote_train_listing,
    remote_file_chunk_command,
    parse_ssh_url,
    pick_offer,
    remote_env_file,
    remote_has_results,
    remote_job_timeout_s,
    scp_base,
    ssh_capture,
    ssh_run,
    require_remote_hub,
    run_vast,
    vast_error_is_transient,
    wait_for_instance,
    wait_for_remote_job,
    wait_for_ssh,
)


def test_vast_error_is_transient_detects_dns_failures() -> None:
    assert vast_error_is_transient("Failed to resolve 'console.vast.ai' ([Errno 11001] getaddrinfo failed)")
    assert vast_error_is_transient("HTTPSConnectionPool: Max retries exceeded")
    assert vast_error_is_transient("offer 1 is not rentable") is False
    assert vast_error_is_transient("offer 1502 is not rentable") is False
    assert vast_error_is_transient("vastai failed: 502 Bad Gateway")


def test_run_vast_retries_transient_dns_errors(monkeypatch) -> None:
    calls = {"n": 0}

    def fake_run(command, capture_output):
        calls["n"] += 1
        if calls["n"] < 3:
            return SimpleNamespace(returncode=1, stdout=b"", stderr=b"getaddrinfo failed")
        return SimpleNamespace(returncode=0, stdout=b"[]", stderr=b"")

    monkeypatch.setattr("mendel.vast_job.find_vastai", lambda: "vastai")
    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    assert run_vast(["show", "instances"]) == "[]"
    assert calls["n"] == 3


def test_decode_cli_output_replaces_invalid_utf8() -> None:
    assert decode_cli_output(b"[]\r\n") == "[]\r\n"
    assert "\ufffd" in decode_cli_output(b"Vast \x90 table")
    assert decode_cli_output(None) == ""


def test_run_vast_decodes_non_utf8_table_output(monkeypatch) -> None:
    def fake_run(command, capture_output):
        return SimpleNamespace(returncode=0, stdout=b"GPU \x90 RTX", stderr=b"")

    monkeypatch.setattr("mendel.vast_job.find_vastai", lambda: "vastai")
    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    text = run_vast(["show", "instances"], raw=False)
    assert "GPU" in text
    assert "RTX" in text


def test_require_remote_hub_raises_when_probe_fails(monkeypatch) -> None:
    monkeypatch.setattr(
        "mendel.vast_job.ssh_capture",
        lambda *args, **kwargs: "HUB_BAD\nNetwork is unreachable",
    )
    try:
        require_remote_hub(Path("id_ed25519"), "root", "127.0.0.1", "22")
    except RuntimeError as exc:
        assert "Hugging Face" in str(exc)
    else:
        raise AssertionError("expected unreachable Hugging Face to fail")


def test_require_remote_hub_accepts_hub_ok(monkeypatch) -> None:
    monkeypatch.setattr(
        "mendel.vast_job.ssh_capture",
        lambda *args, **kwargs: "HUB_OK\n",
    )
    require_remote_hub(Path("id_ed25519"), "root", "127.0.0.1", "22")


def test_wait_for_instance_keeps_polling_after_transient_dns_error(monkeypatch) -> None:
    calls = {"n": 0}

    def fake_run_vast(args, raw=True):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("vastai show instance 1 failed: getaddrinfo failed")
        return '{"actual_status": "running"}'

    monkeypatch.setattr("mendel.vast_job.run_vast", fake_run_vast)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    payload = wait_for_instance(1, timeout_s=30)
    assert payload["actual_status"] == "running"
    assert calls["n"] == 2


def test_gpu_ram_accepts_gb_or_mb() -> None:
    assert gpu_ram_gb({"gpu_ram": 24}) == 24
    assert gpu_ram_gb({"gpu_ram": 24576}) == 24


def test_pick_offer_skips_old_or_slow_machines() -> None:
    offers = [
        {
            "id": 1,
            "gpu_ram": 24576,
            "disk_space": 200,
            "inet_down": 500,
            "compute_cap": 610,
            "dph_total": 0.10,
            "rentable": True,
        },
        {
            "id": 2,
            "gpu_ram": 24576,
            "disk_space": 200,
            "inet_down": 20,
            "compute_cap": 860,
            "dph_total": 0.12,
            "rentable": True,
        },
        {
            "id": 3,
            "gpu_ram": 24576,
            "disk_space": 200,
            "inet_down": 400,
            "compute_cap": 860,
            "dph_total": 0.24,
            "rentable": True,
        },
        {
            "id": 4,
            "gpu_name": "CMP 170HX",
            "gpu_ram": 65536,
            "disk_space": 200,
            "inet_down": 400,
            "compute_cap": 800,
            "dph_total": 0.20,
            "rentable": True,
        },
        {
            "id": 5,
            "gpu_ram": 24576,
            "disk_space": 200,
            "inet_down": 400,
            "compute_cap": 860,
            "dph_total": 0.30,
            "rentable": True,
        },
    ]
    chosen = pick_offer(offers, min_gpu_ram=24, min_disk=60)
    assert chosen["id"] == 3
    skipped = pick_offer(offers, min_gpu_ram=24, min_disk=60, exclude={3})
    assert skipped["id"] == 5
    assert offer_ok(offers[0], min_gpu_ram=24, min_disk=60) is False
    assert offer_ok(offers[3], min_gpu_ram=24, min_disk=60) is False


def test_parse_ssh_url_supports_vast_forms() -> None:
    assert parse_ssh_url("ssh://root@ssh5.vast.ai:12345") == ("root", "ssh5.vast.ai", "12345")
    assert parse_ssh_url("ssh -p 2222 root@1.2.3.4") == ("root", "1.2.3.4", "2222")


def test_instance_status_reads_nested_payload() -> None:
    assert instance_status({"actual_status": "running"}) == "running"
    assert instance_status({"instance": {"status": "loading"}}) == "loading"
    assert instance_payload({"instance": {"status_msg": "pulling image"}})["status_msg"] == "pulling image"


def test_created_instance_id_reads_contract() -> None:
    assert created_instance_id({"new_contract": 67056362}) == 67056362
    try:
        created_instance_id({"success": True})
    except RuntimeError as exc:
        assert "instance id" in str(exc)
    else:
        raise AssertionError("expected missing instance id to fail")


def test_recover_created_instance_id_uses_new_instance(monkeypatch) -> None:
    monkeypatch.setattr(
        "mendel.vast_job.current_instance_ids",
        lambda: {11, 67056362},
    )
    assert instance_ids([{"id": 11}, {"id": 12}]) == {11, 12}
    assert recover_created_instance_id({"success": True}, {11}) == 67056362


def test_active_instance_file_round_trip(tmp_path, monkeypatch) -> None:
    path = tmp_path / "vast-active.json"
    monkeypatch.setattr("mendel.vast_job.ACTIVE_INSTANCE_PATH", path)
    write_active_instance(68066650)
    assert path.exists()
    clear_active_instance(1)
    assert path.exists()
    clear_active_instance(68066650)
    assert not path.exists()


def test_refuse_if_active_instance_blocks_a_live_rental(tmp_path, monkeypatch) -> None:
    path = tmp_path / "vast-active.json"
    monkeypatch.setattr("mendel.vast_job.ACTIVE_INSTANCE_PATH", path)
    write_active_instance(68071312)
    monkeypatch.setattr("mendel.vast_job.current_instance_ids", lambda: {68071312})
    try:
        refuse_if_active_instance()
    except RuntimeError as exc:
        assert "68071312" in str(exc)
    else:
        raise AssertionError("expected leftover Vast instance to block a new rental")


def test_current_git_ref_is_a_branch_name() -> None:
    ref = current_git_ref()
    assert ref
    assert ref != "HEAD"


def test_scp_uses_uppercase_port_flag() -> None:
    command = scp_base(Path("id_ed25519"), "14687")
    assert command[0] == "scp"
    assert "-P" in command
    assert "14687" in command


def test_remote_env_file_uses_unix_newlines(monkeypatch) -> None:
    monkeypatch.setattr("mendel.vast_job.hf_token", lambda: "hf_test_token")
    args = SimpleNamespace(
        hub_repo="aryslansid/mendel-paper1",
        debug=True,
        max_steps=8,
        skip_cycle=True,
        skip_judge=True,
        config="configs/paper1.yaml",
    )
    text = remote_env_file(args)
    assert "\r" not in text
    assert "export MENDEL_CONFIG=configs/paper1.yaml\n" in text


def test_wait_for_ssh_stops_when_instance_exits(monkeypatch) -> None:
    monkeypatch.setattr(
        "mendel.vast_job.run_vast",
        lambda args, raw=True: '{"actual_status": "exited"}',
    )
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    try:
        wait_for_ssh(Path("id_ed25519"), "root", "127.0.0.1", "22", timeout_s=5, instance_id=68081902)
    except RuntimeError as exc:
        assert "exited" in str(exc)
    else:
        raise AssertionError("expected SSH wait to stop after the instance exited")


def test_ssh_run_sends_unix_newlines(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_run(command, check, input):
        captured["input"] = input
        captured["check"] = check
        return None

    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    ssh_run(Path("id_ed25519"), "root", "127.0.0.1", "22", "cat", stdin="export A=1\r\nexport B=2\n")
    assert captured["input"] == b"export A=1\nexport B=2\n"


def test_ssh_run_retries_until_success(monkeypatch) -> None:
    calls = {"n": 0}

    def fake_run(command, check, input):
        calls["n"] += 1
        if calls["n"] < 3:
            raise subprocess.CalledProcessError(255, command)
        return None

    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    ssh_run(Path("id_ed25519"), "root", "127.0.0.1", "22", "echo ok", retries=4)
    assert calls["n"] == 3


def test_ssh_capture_retries_until_success(monkeypatch) -> None:
    calls = {"n": 0}

    class Result:
        def __init__(self, code: int, stdout: bytes = b"", stderr: bytes = b"") -> None:
            self.returncode = code
            self.stdout = stdout
            self.stderr = stderr

    def fake_run(command, capture_output):
        calls["n"] += 1
        if calls["n"] < 3:
            return Result(255, stderr=b"Connection closed")
        return Result(0, stdout=b"DONE\n")

    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    assert ssh_capture(Path("id_ed25519"), "root", "127.0.0.1", "22", "echo DONE") == "DONE\n"
    assert calls["n"] == 3


def test_remote_has_results_reads_done_or_metrics(monkeypatch) -> None:
    monkeypatch.setattr("mendel.vast_job.ssh_capture", lambda *args, **kwargs: "YES\n")
    assert remote_has_results(Path("id_ed25519"), "root", "127.0.0.1", "22") is True
    monkeypatch.setattr("mendel.vast_job.ssh_capture", lambda *args, **kwargs: "NO\n")
    assert remote_has_results(Path("id_ed25519"), "root", "127.0.0.1", "22") is False

    def boom(*args, **kwargs):
        raise RuntimeError("ssh down")

    monkeypatch.setattr("mendel.vast_job.ssh_capture", boom)
    assert remote_has_results(Path("id_ed25519"), "root", "127.0.0.1", "22") is None


def _ignore_job_listing(monkeypatch) -> None:
    monkeypatch.setattr("mendel.vast_job.remote_job_files", lambda *args, **kwargs: {})


def test_remote_file_chunk_command_quotes_paths() -> None:
    command = remote_file_chunk_command("/tmp/adapter model.safetensors", 16, 8)
    assert "python -c" in command
    assert "adapter model.safetensors" in command
    assert command.endswith(" 16 8")


def test_copy_remote_file_chunked_assembles_matching_bytes(monkeypatch, tmp_path) -> None:
    payload = b"abcdefghij"

    def fake_bytes(key, user, host, port, remote, retries=8):
        offset = int(remote.rsplit(" ", 2)[1])
        size = int(remote.rsplit(" ", 1)[1])
        return payload[offset : offset + size]

    monkeypatch.setattr("mendel.vast_job.ssh_capture_bytes", fake_bytes)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    dest = tmp_path / "adapter_model.safetensors"
    copy_remote_file_chunked(
        Path("id_ed25519"),
        "root",
        "127.0.0.1",
        "22",
        "/workspace/adapter_model.safetensors",
        dest,
        len(payload),
    )
    assert dest.read_bytes() == payload


def test_copy_results_ignores_partial_metrics_file(monkeypatch, tmp_path) -> None:
    class Result:
        def __init__(self) -> None:
            self.returncode = 1
            self.stdout = ""
            self.stderr = "Connection closed"

    monkeypatch.setattr("mendel.vast_job.subprocess.run", lambda *args, **kwargs: Result())
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "mendel.vast_job.remote_train_files",
        lambda *args, **kwargs: {"metrics.jsonl": 3, "final/adapter_model.safetensors": 12},
    )
    monkeypatch.setattr(
        "mendel.vast_job.copy_listed_files_chunked",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("chunk copy failed")),
    )
    _ignore_job_listing(monkeypatch)
    local_dir = tmp_path / "vast-67056362"
    local_dir.mkdir()
    (local_dir / "metrics.jsonl").write_bytes(b"{}\n")
    copied = copy_results(
        67056362,
        local_dir,
        key=Path("id_ed25519"),
        user="root",
        host="127.0.0.1",
        port="22",
    )
    assert copied is False


def test_copy_results_reports_failure_after_retries(monkeypatch, tmp_path) -> None:
    class Result:
        def __init__(self) -> None:
            self.returncode = 1
            self.stdout = ""
            self.stderr = "Connection closed"

    monkeypatch.setattr("mendel.vast_job.subprocess.run", lambda *args, **kwargs: Result())
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("mendel.vast_job.remote_train_files", lambda *args, **kwargs: None)
    _ignore_job_listing(monkeypatch)
    copied = copy_results(
        67056362,
        tmp_path / "vast-67056362",
        key=Path("id_ed25519"),
        user="root",
        host="127.0.0.1",
        port="22",
    )
    assert copied is False


def test_copy_results_succeeds_when_train_files_arrive(monkeypatch, tmp_path) -> None:
    class Result:
        def __init__(self, code: int) -> None:
            self.returncode = code
            self.stdout = ""
            self.stderr = "" if code == 0 else "Connection closed"

    def fake_run(command, capture_output, text=False):
        src = command[-2]
        dst = Path(command[-1])
        if "outputs/paper1/train" in src:
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "metrics.jsonl").write_bytes(b"{}\n")
            return Result(0)
        dst.mkdir(parents=True, exist_ok=True)
        return Result(0)

    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "mendel.vast_job.remote_train_files",
        lambda *args, **kwargs: {"metrics.jsonl": 3},
    )
    _ignore_job_listing(monkeypatch)
    local_dir = tmp_path / "vast-67056362"
    copied = copy_results(
        67056362,
        local_dir,
        key=Path("id_ed25519"),
        user="root",
        host="127.0.0.1",
        port="22",
    )
    assert copied is True


def test_copy_results_rejects_empty_train_dir(monkeypatch, tmp_path) -> None:
    class Result:
        def __init__(self, code: int) -> None:
            self.returncode = code
            self.stdout = ""
            self.stderr = "" if code == 0 else "Connection closed"

    def fake_run(command, capture_output, text=False):
        src = command[-2]
        dst = Path(command[-1])
        if "outputs/paper1/train" in src:
            dst.mkdir(parents=True, exist_ok=True)
            return Result(0)
        dst.mkdir(parents=True, exist_ok=True)
        return Result(0)

    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("mendel.vast_job.remote_train_files", lambda *args, **kwargs: {})
    _ignore_job_listing(monkeypatch)
    copied = copy_results(
        67056362,
        tmp_path / "vast-67056362",
        key=Path("id_ed25519"),
        user="root",
        host="127.0.0.1",
        port="22",
    )
    assert copied is False


def test_copy_results_recovers_truncated_checkpoint_files_with_chunks(
    monkeypatch, tmp_path
) -> None:
    class Result:
        def __init__(self) -> None:
            self.returncode = 0
            self.stdout = ""
            self.stderr = ""

    def fake_run(command, capture_output, text=False):
        dst = Path(command[-1])
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "metrics.jsonl").write_bytes(b"{}\n")
        adapter = dst / "final" / "adapter_model.safetensors"
        adapter.parent.mkdir(parents=True, exist_ok=True)
        adapter.write_bytes(b"partial")
        return Result()

    def fake_chunked(files, remote_root, local_root, **kwargs):
        (local_root / "metrics.jsonl").write_bytes(b"{}\n")
        adapter = local_root / "final" / "adapter_model.safetensors"
        adapter.parent.mkdir(parents=True, exist_ok=True)
        adapter.write_bytes(b"x" * 59001752)

    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "mendel.vast_job.remote_train_files",
        lambda *args, **kwargs: {
            "metrics.jsonl": 3,
            "final/adapter_model.safetensors": 59001752,
        },
    )
    monkeypatch.setattr("mendel.vast_job.copy_listed_files_chunked", fake_chunked)
    _ignore_job_listing(monkeypatch)
    copied = copy_results(
        68088297,
        tmp_path / "vast-68088297",
        key=Path("id_ed25519"),
        user="root",
        host="127.0.0.1",
        port="22",
    )
    assert copied is True
    adapter = tmp_path / "vast-68088297" / "final" / "adapter_model.safetensors"
    assert adapter.stat().st_size == 59001752


def test_remote_ref_sha_prefers_branch_then_peeled_tag(monkeypatch) -> None:
    from mendel.vast_job import remote_ref_sha

    def fake_ls_remote(command, cwd, text):
        assert command[:3] == ["git", "ls-remote", "origin"]
        ref = command[3]
        if ref == "paper1-smoke-fixes":
            return "aaa111\trefs/heads/paper1-smoke-fixes\n"
        if ref == "v1.0":
            return "tagobj\trefs/tags/v1.0\ncommit1\trefs/tags/v1.0^{}\n"
        return ""

    monkeypatch.setattr("mendel.vast_job.subprocess.check_output", fake_ls_remote)
    assert remote_ref_sha("paper1-smoke-fixes") == "aaa111"
    assert remote_ref_sha("v1.0") == "commit1"


def test_local_failed_without_results_reads_exit_file(tmp_path) -> None:
    job = tmp_path / "job"
    job.mkdir()
    (job / "EXIT").write_text("1\n", encoding="utf-8")
    assert local_failed_without_results(tmp_path) is True
    (tmp_path / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
    assert local_failed_without_results(tmp_path) is False


def test_gpu_job_installs_sd3_tokenizer_deps_for_cycle() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "gpu_job.sh"
    text = script.read_text(encoding="utf-8")
    cycle_block = text.split('if [[ "${MENDEL_SKIP_CYCLE}" != "1" ]]; then', 1)[1]
    cycle_block = cycle_block.split("fi", 1)[0]
    assert "diffusers==0.32.2" in cycle_block
    assert "dreamsim==0.2.1" in cycle_block
    assert "sentencepiece==0.2.0" in cycle_block
    assert "protobuf==5.29.3" in cycle_block
    assert 'path_in_repo=f"run/{name}"' in text
    assert '("start", "last", "final")' in text
    debug_block = text.split('if [[ "${MENDEL_DEBUG}" == "1" ]]; then', 1)[1]
    debug_block, rest = debug_block.split("\nelse\n", 1)
    full_block = rest.split("\nfi\n", 1)[0]
    assert 'build-splits --config "$CONFIG" --limit "$SPLIT_LIMIT"' in debug_block
    assert "prepare-pilot" in debug_block
    assert "prepare-pilot" not in full_block
    assert "--limit" not in full_block
    assert 'build-splits --config "$CONFIG" --out data/paper1/splits' in full_block
    assert 'python -m mendel prepare --config "$CONFIG"' in full_block
    eval_block = text.split('if [[ "${MENDEL_EVAL_ONLY}" == "1" ]]; then', 1)[1]
    eval_block = eval_block.split("\nelse\n", 1)[0]
    assert 'python -m mendel prepare --config "$CONFIG" --only val' in eval_block
    assert "python -m mendel eval-val --config" in eval_block
    assert "python -m mendel train" not in eval_block


def test_remote_job_timeout_is_longer_for_full_runs() -> None:
    smoke = SimpleNamespace(debug=True, skip_cycle=True, skip_judge=True)
    sixteen = SimpleNamespace(debug=True, skip_cycle=True, skip_judge=True, max_steps=16)
    longer = SimpleNamespace(debug=True, skip_cycle=True, skip_judge=True, max_steps=200)
    cycle = SimpleNamespace(debug=True, skip_cycle=False, skip_judge=True, max_steps=8)
    full = SimpleNamespace(debug=False, skip_cycle=False, skip_judge=False)
    assert remote_job_timeout_s(smoke) == 3 * 3600
    # The 16-step Vast debug run finished in about 48 minutes, under the 3 hour floor.
    assert remote_job_timeout_s(sixteen) == 3 * 3600
    assert remote_job_timeout_s(longer) == 30 * 60 + 200 * 3 * 60
    assert remote_job_timeout_s(cycle) == 24 * 3600
    assert remote_job_timeout_s(full) == 72 * 3600


def test_full_dataset_requests_more_disk_than_debug() -> None:
    debug = SimpleNamespace(debug=True, skip_cycle=True)
    cycle = SimpleNamespace(debug=True, skip_cycle=False)
    paper = SimpleNamespace(debug=False, skip_cycle=True)
    paper_full = SimpleNamespace(debug=False, skip_cycle=False)
    assert job_min_disk_gb(debug) == 80.0
    assert job_min_disk_gb(cycle) == 100.0
    assert job_min_disk_gb(paper) == 200.0
    assert job_min_disk_gb(paper_full) == 200.0


def test_parse_remote_train_listing_keeps_spaces_in_names() -> None:
    files = parse_remote_train_listing(
        "3 metrics.jsonl\n12 final/adapter model.safetensors\n"
    )
    assert files == {
        "metrics.jsonl": 3,
        "final/adapter model.safetensors": 12,
    }
    assert parse_remote_train_listing("MISSING\n") == {}
    assert parse_remote_train_listing("not-a-size metrics.jsonl\n") is None


def test_local_train_matches_requires_metrics_and_sizes(tmp_path) -> None:
    (tmp_path / "metrics.jsonl").write_bytes(b"{}\n")
    adapter = tmp_path / "final" / "adapter_model.safetensors"
    adapter.parent.mkdir()
    adapter.write_bytes(b"partial")
    assert local_train_matches(tmp_path, {"metrics.jsonl": 3}) is True
    assert local_train_matches(tmp_path, {}) is False
    assert (
        local_train_matches(
            tmp_path,
            {"metrics.jsonl": 3, "final/adapter_model.safetensors": 59001752},
        )
        is False
    )


def _openssh_copy(src: str, dst: Path, files: dict[str, bytes]) -> None:
    remote_path = src.split(":", 1)[1]
    copy_contents = remote_path.endswith("/.")
    remote_name = remote_path.rstrip("/.").rsplit("/", 1)[-1]
    if copy_contents or not dst.exists():
        target = dst
    else:
        target = dst / remote_name
    target.mkdir(parents=True, exist_ok=True)
    for relative, data in files.items():
        path = target / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def test_copy_results_recopy_does_not_nest_job_dir(monkeypatch, tmp_path) -> None:
    train_files = {"metrics.jsonl": b"{}\n"}
    job_files = {
        "DONE": b"",
        "EXIT": b"0\n",
        "run.log": b"gpu job done\n",
    }

    class Result:
        def __init__(self) -> None:
            self.returncode = 0
            self.stdout = ""
            self.stderr = ""

    def fake_run(command, capture_output, text=False):
        src = command[-2]
        dst = Path(command[-1])
        if "outputs/paper1/train" in src:
            _openssh_copy(src, dst, train_files)
        elif "/workspace/job" in src:
            _openssh_copy(src, dst, job_files)
        return Result()

    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "mendel.vast_job.remote_train_files",
        lambda *args, **kwargs: {"metrics.jsonl": 3},
    )
    monkeypatch.setattr(
        "mendel.vast_job.remote_job_files",
        lambda *args, **kwargs: {"DONE": 0, "EXIT": 2, "run.log": 13},
    )
    local_dir = tmp_path / "vast-68088297"
    local_dir.mkdir()
    first = copy_results(
        68088297,
        local_dir,
        key=Path("id_ed25519"),
        user="root",
        host="127.0.0.1",
        port="22",
    )
    nested = local_dir / "job" / "job"
    nested.mkdir(parents=True)
    (nested / "run.log").write_bytes(b"stale nested copy\n")
    second = copy_results(
        68088297,
        local_dir,
        key=Path("id_ed25519"),
        user="root",
        host="127.0.0.1",
        port="22",
    )
    assert first is True
    assert second is True
    assert (local_dir / "job" / "run.log").read_bytes() == b"gpu job done\n"
    assert not (local_dir / "job" / "job").exists()


def test_copy_results_keeps_train_success_if_job_log_copy_fails(monkeypatch, tmp_path) -> None:
    class Result:
        def __init__(self, code: int) -> None:
            self.returncode = code
            self.stdout = ""
            self.stderr = "" if code == 0 else "Connection closed"

    def fake_run(command, capture_output, text=False):
        src = command[-2]
        dst = Path(command[-1])
        if "outputs/paper1/train" in src:
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "metrics.jsonl").write_bytes(b"{}\n")
            return Result(0)
        return Result(1)

    monkeypatch.setattr("mendel.vast_job.subprocess.run", fake_run)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(
        "mendel.vast_job.remote_train_files",
        lambda *args, **kwargs: {"metrics.jsonl": 3},
    )
    monkeypatch.setattr("mendel.vast_job.remote_job_files", lambda *args, **kwargs: None)
    copied = copy_results(
        67056362,
        tmp_path / "vast-67056362",
        key=Path("id_ed25519"),
        user="root",
        host="127.0.0.1",
        port="22",
    )
    assert copied is True


def test_wait_for_remote_job_streams_new_bytes_and_recovers_from_truncate(
    monkeypatch, capsys
) -> None:
    state = {"log": b"hello\n", "polls": 0}

    def fake_capture(key, user, host, port, remote, retries=8):
        if "wc -c" in remote:
            return f"{len(state['log'])}\n"
        if "echo DONE" in remote:
            state["polls"] += 1
            if state["polls"] == 1:
                state["log"] = b"hello\nworld\n"
                return "RUNNING\n"
            if state["polls"] == 2:
                state["log"] = b"rotated\n"
                return "RUNNING\n"
            state["log"] = b"rotated\ndone\n"
            return "DONE\n"
        raise AssertionError(remote)

    def fake_bytes(key, user, host, port, remote, retries=8):
        start = int(remote.split("tail -c +", 1)[1].split()[0])
        return state["log"][start - 1 :]

    monkeypatch.setattr("mendel.vast_job.ssh_capture", fake_capture)
    monkeypatch.setattr("mendel.vast_job.ssh_capture_bytes", fake_bytes)
    monkeypatch.setattr("mendel.vast_job.time.sleep", lambda _seconds: None)
    wait_for_remote_job(Path("id_ed25519"), "root", "127.0.0.1", "22", timeout_s=30)
    output = capsys.readouterr().out
    assert "hello" in output
    assert "world" in output
    assert "rotated" in output
    assert "done" in output
