import json
import signal
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

import pytest

from Scripts import hybrid_router


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_checked_in_configs_validate_without_pyyaml():
    assert hybrid_router.validate_all() == []


def test_canonical_profile_exposes_requested_workflows():
    shared_root = (
        hybrid_router.PROFILE_DIR / "Workflows" / "_hybrid_router"
    )
    assert {path.name for path in shared_root.iterdir() if path.is_dir()} == {
        "local-fast",
        "local-code",
        "local-heavy",
        "remote-cheap",
        "remote-strong",
        "cheap-code",
        "balanced-code",
        "best-code",
    }


def test_code_tiers_are_local_first():
    shared_root = hybrid_router.PROFILE_DIR / "Workflows" / "_hybrid_router"
    cheap = json.loads(
        (shared_root / "cheap-code" / "_DefaultWorkflow.json").read_text()
    )
    balanced = json.loads(
        (shared_root / "balanced-code" / "_DefaultWorkflow.json").read_text()
    )
    best = json.loads(
        (shared_root / "best-code" / "_DefaultWorkflow.json").read_text()
    )

    assert [node["endpointName"] for node in cheap["nodes"]] == [
        "Local-Code-Endpoint"
    ]
    assert [node["endpointName"] for node in balanced["nodes"]] == [
        "Local-Code-Endpoint",
        "Remote-Cheap-Endpoint",
    ]
    assert [node["endpointName"] for node in best["nodes"]] == [
        "Local-Heavy-Endpoint",
        "Remote-Strong-Endpoint",
    ]


def test_litellm_validator_reports_missing_alias(tmp_path):
    config = tmp_path / "litellm.yaml"
    config.write_text(
        "model_list:\n"
        "  - model_name: remote-cheap\n"
        "    litellm_params:\n"
        "      model: os.environ/HYBRID_REMOTE_CHEAP_MODEL\n"
        "      api_key: os.environ/OPENAI_API_KEY\n",
        encoding="utf-8",
    )

    errors = hybrid_router.validate_litellm_config(config)

    assert any("remote-strong" in error for error in errors)


def test_probe_models_sends_bearer_key_and_extracts_models():
    response = FakeResponse({"data": [{"id": "model-b"}, {"id": "model-a"}]})

    with patch("Scripts.hybrid_router.urlopen", return_value=response) as mock_open:
        result = hybrid_router.probe_models(
            "oMLX",
            "http://127.0.0.1:8000",
            "OMLX_API_KEY",
            environ={"OMLX_API_KEY": "top-secret"},
        )

    request = mock_open.call_args.args[0]
    assert request.get_header("Authorization") == "Bearer top-secret"
    assert result.state == "ok"
    assert result.models == ("model-a", "model-b")
    assert "top-secret" not in result.detail


def test_probe_models_reports_auth_without_exposing_key():
    error = HTTPError(
        "http://127.0.0.1:8000/v1/models",
        401,
        "Unauthorized",
        hdrs=None,
        fp=None,
    )

    with patch("Scripts.hybrid_router.urlopen", side_effect=error):
        result = hybrid_router.probe_models(
            "oMLX",
            "http://127.0.0.1:8000",
            "OMLX_API_KEY",
            environ={"OMLX_API_KEY": "top-secret"},
        )

    assert result.state == "auth"
    assert result.detail == "authentication required (OMLX_API_KEY is set)"
    assert "top-secret" not in result.detail


def test_collect_status_uses_wilmer_port_override():
    with patch("Scripts.hybrid_router.probe_models") as probe:
        probe.side_effect = [
            hybrid_router.ProbeResult("oMLX", "", "ok"),
            hybrid_router.ProbeResult("LiteLLM", "", "ok"),
            hybrid_router.ProbeResult("Wilmer", "", "ok"),
        ]

        hybrid_router.collect_status(5050, timeout=1.5, environ={})

    assert probe.call_args_list[2].args[1] == "http://127.0.0.1:5050"
    assert probe.call_args_list[0].args[2] == "OMLX_API_KEY"
    assert probe.call_args_list[1].args[2] == "LITELLM_MASTER_KEY"


def test_materialized_profile_resolves_secrets_and_cleans_up():
    runtime_parent = None
    with hybrid_router.materialize_runtime_profile(
        environ={
            "OMLX_API_KEY": "omlx-secret",
            "LITELLM_MASTER_KEY": "litellm-secret",
        }
    ) as runtime_profile:
        runtime_parent = runtime_profile.parent
        local = json.loads(
            (
                runtime_profile
                / "Endpoints"
                / "hybrid-router"
                / "Local-Code-Endpoint.json"
            ).read_text(encoding="utf-8")
        )
        remote = json.loads(
            (
                runtime_profile
                / "Endpoints"
                / "hybrid-router"
                / "Remote-Cheap-Endpoint.json"
            ).read_text(encoding="utf-8")
        )
        assert local["apiKey"] == "omlx-secret"
        assert remote["apiKey"] == "litellm-secret"
        checked_in = (
            hybrid_router.PROFILE_DIR
            / "Endpoints"
            / "hybrid-router"
            / "Local-Code-Endpoint.json"
        ).read_text(encoding="utf-8")
        assert "omlx-secret" not in checked_in
        assert "env:OMLX_API_KEY" in checked_in

    assert runtime_parent is not None
    assert not runtime_parent.exists()


def test_port_conflict_returns_bind_error():
    fake_socket = MagicMock()
    fake_socket.__enter__.return_value = fake_socket
    fake_socket.bind.side_effect = OSError("address already in use")

    with patch("Scripts.hybrid_router.socket.socket", return_value=fake_socket):
        assert hybrid_router.port_conflict(5000) == "address already in use"


def test_launch_rejects_occupied_default_port_before_starting_processes():
    with (
        patch("Scripts.hybrid_router.port_conflict", return_value="address in use"),
        patch("Scripts.hybrid_router.subprocess.Popen") as popen,
    ):
        with pytest.raises(hybrid_router.HybridRouterError, match="AirPlay Receiver"):
            hybrid_router.launch_stack(port=5000)

    popen.assert_not_called()


def test_wilmer_command_uses_profile_user_and_port(tmp_path):
    command = hybrid_router.build_wilmer_command(tmp_path, 5050)

    assert command[-6:] == [
        "--ConfigDirectory",
        str(tmp_path),
        "--User",
        "hybrid-router",
        "--port",
        "5050",
    ]
    assert "OMLX_API_KEY" not in " ".join(command)


def test_build_litellm_command_has_no_secrets():
    with patch("Scripts.hybrid_router.shutil.which", return_value="/venv/bin/litellm"):
        command = hybrid_router.build_litellm_command()

    assert command[0] == "/venv/bin/litellm"
    assert command[-2:] == ["--port", "4000"]
    assert not any("secret" in argument.lower() for argument in command)


def test_forward_signal_targets_each_live_process_group():
    live = MagicMock(pid=101)
    live.poll.return_value = None
    exited = MagicMock(pid=202)
    exited.poll.return_value = 0

    with patch("Scripts.hybrid_router.os.killpg") as killpg:
        hybrid_router._forward_signal([live, exited], signal.SIGTERM)

    killpg.assert_called_once_with(101, signal.SIGTERM)


def test_stop_children_escalates_after_timeout():
    child = MagicMock(pid=303)
    child.poll.return_value = None
    child.wait.side_effect = [subprocess.TimeoutExpired("wilmer", 5), None]

    with (
        patch("Scripts.hybrid_router._forward_signal") as forward,
        patch("Scripts.hybrid_router.os.killpg") as killpg,
    ):
        hybrid_router._stop_children([child], timeout=0.01)

    forward.assert_called_once_with([child], signal.SIGTERM)
    killpg.assert_called_once_with(303, signal.SIGKILL)


def test_main_status_returns_nonzero_when_a_service_is_unavailable(capsys):
    results = [
        hybrid_router.ProbeResult("oMLX", "http://omlx", "ok", ("local",)),
        hybrid_router.ProbeResult("LiteLLM", "http://litellm", "down", detail="refused"),
        hybrid_router.ProbeResult("Wilmer", "http://wilmer", "ok", ("hybrid-router",)),
    ]

    with patch("Scripts.hybrid_router.collect_status", return_value=results) as collect:
        result = hybrid_router.main(["status", "--port", "5050"])

    assert result == 1
    collect.assert_called_once_with(5050, timeout=2.0)
    output = capsys.readouterr().out
    assert "LiteLLM" in output
    assert "down" in output
