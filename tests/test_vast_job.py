from pathlib import Path

from mendel.vast_job import (
    current_git_ref,
    gpu_ram_gb,
    instance_status,
    offer_ok,
    parse_ssh_url,
    pick_offer,
    scp_base,
)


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
    ]
    chosen = pick_offer(offers, min_gpu_ram=24, min_disk=60)
    assert chosen["id"] == 3
    assert offer_ok(offers[0], min_gpu_ram=24, min_disk=60) is False


def test_parse_ssh_url_supports_vast_forms() -> None:
    assert parse_ssh_url("ssh://root@ssh5.vast.ai:12345") == ("root", "ssh5.vast.ai", "12345")
    assert parse_ssh_url("ssh -p 2222 root@1.2.3.4") == ("root", "1.2.3.4", "2222")


def test_instance_status_reads_nested_payload() -> None:
    assert instance_status({"actual_status": "running"}) == "running"
    assert instance_status({"instance": {"status": "loading"}}) == "loading"


def test_current_git_ref_is_a_branch_name() -> None:
    ref = current_git_ref()
    assert ref
    assert ref != "HEAD"


def test_scp_uses_uppercase_port_flag() -> None:
    command = scp_base(Path("id_ed25519"), "14687")
    assert command[0] == "scp"
    assert "-P" in command
    assert "14687" in command
