#!/usr/bin/env python3
"""Operate the local oMLX + LiteLLM + Wilmer hybrid router stack."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


REPO_ROOT = Path(__file__).resolve().parents[1]
INTEGRATION_DIR = REPO_ROOT / "integrations" / "hybrid-router"
PROFILE_DIR = REPO_ROOT / "Public" / "Configs"
LITELLM_CONFIG = INTEGRATION_DIR / "litellm.yaml"
DEFAULT_WILMER_PORT = 5000
DEFAULT_LITELLM_PORT = 4000
DEFAULT_OMLX_PORT = 8000
MODEL_DEFAULTS = {
    "HYBRID_REMOTE_CHEAP_MODEL": "openai/gpt-4.1-mini",
    "HYBRID_REMOTE_STRONG_MODEL": "openai/gpt-4.1",
}
SECRET_SENTINELS = {
    "env:OMLX_API_KEY": "OMLX_API_KEY",
    "env:LITELLM_MASTER_KEY": "LITELLM_MASTER_KEY",
}


class HybridRouterError(RuntimeError):
    """An actionable hybrid-router configuration or runtime error."""


@dataclass(frozen=True)
class ProbeResult:
    name: str
    url: str
    state: str
    models: tuple[str, ...] = ()
    detail: str = ""

    @property
    def available(self) -> bool:
        return self.state == "ok"


def _load_json(path: Path):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise HybridRouterError(f"Missing required profile file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise HybridRouterError(
            f"Invalid JSON in {path}: line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc


def _profile_endpoint_names(profile_dir: Path) -> set[str]:
    endpoint_dir = profile_dir / "Endpoints" / "hybrid-router"
    if not endpoint_dir.is_dir():
        raise HybridRouterError(f"Missing endpoint directory: {endpoint_dir}")
    return {path.stem for path in endpoint_dir.glob("*.json")}


def validate_profile(profile_dir: Path = PROFILE_DIR) -> list[str]:
    """Validate the canonical Wilmer profile and its cross-file references."""
    errors: list[str] = []
    required = [
        profile_dir / "Users" / "hybrid-router.json",
        profile_dir / "ApiTypes" / "Open-AI-API.json",
        profile_dir / "PromptTemplates" / "chatml.json",
        profile_dir / "Presets" / "OpenAiCompatibleApis" / "hybrid-router" / "Local-Code-Preset.json",
        profile_dir / "Workflows" / "hybrid-router" / "_DefaultWorkflow.json",
    ]
    for path in required:
        if not path.is_file():
            errors.append(f"missing required file: {path}")

    profile_paths = [
        profile_dir / "Users" / "hybrid-router.json",
        profile_dir / "Routing" / "hybrid-router.json",
        *sorted((profile_dir / "Endpoints" / "hybrid-router").glob("*.json")),
        *sorted(
            (profile_dir / "Presets" / "OpenAiCompatibleApis" / "hybrid-router").glob("*.json")
        ),
        *sorted((profile_dir / "Workflows" / "hybrid-router").glob("*.json")),
        *sorted((profile_dir / "Workflows" / "_hybrid_router").glob("*/*.json")),
    ]
    json_documents: dict[Path, object] = {}
    for path in profile_paths:
        try:
            json_documents[path] = _load_json(path)
        except HybridRouterError as exc:
            errors.append(str(exc))

    if errors:
        return errors

    user_path = profile_dir / "Users" / "hybrid-router.json"
    user = json_documents[user_path]
    if not isinstance(user, dict):
        errors.append(f"{user_path} must contain a JSON object")
        return errors
    expected_user_values = {
        "port": DEFAULT_WILMER_PORT,
        "endpointConfigsSubDirectory": "hybrid-router",
        "presetConfigsSubDirectoryOverride": "hybrid-router",
    }
    for key, expected in expected_user_values.items():
        if user.get(key) != expected:
            errors.append(f"{user_path}: {key!r} must be {expected!r}")

    try:
        endpoint_names = _profile_endpoint_names(profile_dir)
    except HybridRouterError as exc:
        errors.append(str(exc))
        endpoint_names = set()

    for path, document in json_documents.items():
        if "/Endpoints/" in path.as_posix():
            if not isinstance(document, dict):
                errors.append(f"{path} must contain a JSON object")
                continue
            api_type = document.get("apiTypeConfigFileName")
            prompt_template = document.get("promptTemplate")
            if not (profile_dir / "ApiTypes" / f"{api_type}.json").is_file():
                errors.append(f"{path}: unknown API type {api_type!r}")
            if not (profile_dir / "PromptTemplates" / f"{prompt_template}.json").is_file():
                errors.append(f"{path}: unknown prompt template {prompt_template!r}")
            api_key = document.get("apiKey")
            if api_key not in SECRET_SENTINELS:
                errors.append(
                    f"{path}: apiKey must be an env sentinel, not a literal secret"
                )

        if "/Workflows/" in path.as_posix():
            nodes = document if isinstance(document, list) else document.get("nodes") if isinstance(document, dict) else None
            if not isinstance(nodes, list):
                errors.append(f"{path} must contain a node array")
                continue
            for index, node in enumerate(nodes):
                if not isinstance(node, dict):
                    errors.append(f"{path}: node {index} must be an object")
                    continue
                endpoint_name = node.get("endpointName")
                if endpoint_name and endpoint_name not in endpoint_names:
                    errors.append(
                        f"{path}: node {index} references unknown endpoint {endpoint_name!r}"
                    )
                preset = node.get("preset")
                if preset and not (
                    profile_dir
                    / "Presets"
                    / "OpenAiCompatibleApis"
                    / "hybrid-router"
                    / f"{preset}.json"
                ).is_file():
                    errors.append(f"{path}: node {index} references unknown preset {preset!r}")

    shared_root = profile_dir / "Workflows" / "_hybrid_router"
    expected_workflows = {
        "local-fast",
        "local-code",
        "local-heavy",
        "remote-cheap",
        "remote-strong",
        "cheap-code",
        "balanced-code",
        "best-code",
    }
    actual_workflows = {
        path.name for path in shared_root.iterdir() if path.is_dir()
    } if shared_root.is_dir() else set()
    if actual_workflows != expected_workflows:
        errors.append(
            f"{shared_root}: expected workflows {sorted(expected_workflows)}, "
            f"found {sorted(actual_workflows)}"
        )

    return errors


_MODEL_NAME_RE = re.compile(r"^\s*-\s+model_name:\s*([\"']?)([^\"'#\s]+)\1\s*(?:#.*)?$")
_KEY_VALUE_RE = re.compile(r"^\s+([A-Za-z_][\w-]*):\s*([\"']?)(.*?)\2\s*(?:#.*)?$")


def _parse_litellm_models(text: str) -> dict[str, dict[str, str]]:
    """Parse the small model_list subset needed here without a YAML dependency."""
    if "\t" in text:
        raise HybridRouterError("LiteLLM YAML must use spaces, not tabs")
    if not re.search(r"(?m)^model_list:\s*(?:#.*)?$", text):
        raise HybridRouterError("LiteLLM YAML is missing top-level model_list")

    models: dict[str, dict[str, str]] = {}
    current: str | None = None
    in_params = False
    params_indent = -1
    for raw_line in text.splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        model_match = _MODEL_NAME_RE.match(raw_line)
        if model_match:
            current = model_match.group(2)
            if current in models:
                raise HybridRouterError(f"duplicate LiteLLM model_name: {current}")
            models[current] = {}
            in_params = False
            continue
        if current is None:
            continue
        indent = len(raw_line) - len(raw_line.lstrip())
        if re.match(r"^\s+litellm_params:\s*(?:#.*)?$", raw_line):
            in_params = True
            params_indent = indent
            continue
        if in_params and indent > params_indent:
            value_match = _KEY_VALUE_RE.match(raw_line)
            if value_match:
                models[current][value_match.group(1)] = value_match.group(3)
        elif indent <= params_indent:
            in_params = False
    return models


def validate_litellm_config(path: Path = LITELLM_CONFIG) -> list[str]:
    errors: list[str] = []
    try:
        text = path.read_text(encoding="utf-8")
        models = _parse_litellm_models(text)
    except FileNotFoundError:
        return [f"missing LiteLLM config: {path}"]
    except (OSError, HybridRouterError) as exc:
        return [str(exc)]

    expected = {
        "remote-cheap": ("HYBRID_REMOTE_CHEAP_MODEL", "OPENAI_API_KEY"),
        "remote-strong": ("HYBRID_REMOTE_STRONG_MODEL", "OPENAI_API_KEY"),
    }
    for alias, (model_env, key_env) in expected.items():
        params = models.get(alias)
        if params is None:
            errors.append(f"{path}: missing model alias {alias!r}")
            continue
        if params.get("model") != f"os.environ/{model_env}":
            errors.append(f"{path}: {alias} model must use os.environ/{model_env}")
        if params.get("api_key") != f"os.environ/{key_env}":
            errors.append(f"{path}: {alias} api_key must use os.environ/{key_env}")

    for alias, params in models.items():
        api_key = params.get("api_key", "")
        if api_key and not api_key.startswith("os.environ/"):
            errors.append(f"{path}: {alias} embeds an API key instead of using the environment")
    return errors


def validate_all(
    profile_dir: Path = PROFILE_DIR, litellm_config: Path = LITELLM_CONFIG
) -> list[str]:
    return validate_profile(profile_dir) + validate_litellm_config(litellm_config)


def _extract_models(payload: object) -> tuple[str, ...]:
    if not isinstance(payload, dict):
        return ()
    data = payload.get("data")
    if not isinstance(data, list):
        return ()
    models = [
        item["id"]
        for item in data
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    ]
    return tuple(sorted(models))


def probe_models(
    name: str,
    base_url: str,
    key_env: str | None = None,
    *,
    timeout: float = 2.0,
    environ: Mapping[str, str] = os.environ,
) -> ProbeResult:
    url = f"{base_url.rstrip('/')}/v1/models"
    headers = {"Accept": "application/json"}
    key = environ.get(key_env, "") if key_env else ""
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(url, headers=headers, method="GET")
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return ProbeResult(name=name, url=url, state="ok", models=_extract_models(payload))
    except HTTPError as exc:
        if exc.code in (401, 403):
            detail = f"authentication required ({key_env} is {'set' if key else 'not set'})"
            return ProbeResult(name=name, url=url, state="auth", detail=detail)
        return ProbeResult(name=name, url=url, state="error", detail=f"HTTP {exc.code}")
    except (URLError, TimeoutError, socket.timeout, ConnectionError) as exc:
        reason = getattr(exc, "reason", exc)
        return ProbeResult(name=name, url=url, state="down", detail=str(reason))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return ProbeResult(name=name, url=url, state="error", detail=f"invalid JSON: {exc}")


def collect_status(
    wilmer_port: int = DEFAULT_WILMER_PORT,
    *,
    timeout: float = 2.0,
    environ: Mapping[str, str] = os.environ,
) -> list[ProbeResult]:
    return [
        probe_models(
            "oMLX",
            f"http://127.0.0.1:{DEFAULT_OMLX_PORT}",
            "OMLX_API_KEY",
            timeout=timeout,
            environ=environ,
        ),
        probe_models(
            "LiteLLM",
            f"http://127.0.0.1:{DEFAULT_LITELLM_PORT}",
            "LITELLM_MASTER_KEY",
            timeout=timeout,
            environ=environ,
        ),
        probe_models(
            "Wilmer",
            f"http://127.0.0.1:{wilmer_port}",
            timeout=timeout,
            environ=environ,
        ),
    ]


def port_conflict(port: int, host: str = "127.0.0.1") -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
    except OSError as exc:
        return str(exc)
    return None


def _replace_sentinels(value, environ: Mapping[str, str]):
    if isinstance(value, dict):
        return {key: _replace_sentinels(item, environ) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_sentinels(item, environ) for item in value]
    if isinstance(value, str) and value in SECRET_SENTINELS:
        return environ.get(SECRET_SENTINELS[value], "")
    return value


@contextlib.contextmanager
def materialize_runtime_profile(
    profile_dir: Path = PROFILE_DIR,
    *,
    environ: Mapping[str, str] = os.environ,
) -> Iterator[Path]:
    """Copy the profile privately and resolve secret sentinels for this run only."""
    temp_root = Path(tempfile.mkdtemp(prefix="wilmer-hybrid-router-"))
    os.chmod(temp_root, 0o700)
    runtime_profile = temp_root / "Configs"
    try:
        shutil.copytree(profile_dir, runtime_profile)
        for path in runtime_profile.rglob("*.json"):
            document = _load_json(path)
            resolved = _replace_sentinels(document, environ)
            path.write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
            os.chmod(path, 0o600)
        yield runtime_profile
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def build_wilmer_command(runtime_profile: Path, port: int) -> list[str]:
    return [
        sys.executable,
        str(REPO_ROOT / "server.py"),
        "--ConfigDirectory",
        str(runtime_profile),
        "--User",
        "hybrid-router",
        "--port",
        str(port),
    ]


def build_litellm_command() -> list[str]:
    executable = shutil.which("litellm")
    if not executable:
        raise HybridRouterError(
            "LiteLLM executable not found. Install requirements-hybrid-router.txt "
            "or run without --with-litellm."
        )
    return [
        executable,
        "--config",
        str(LITELLM_CONFIG),
        "--host",
        "127.0.0.1",
        "--port",
        str(DEFAULT_LITELLM_PORT),
    ]


def _forward_signal(children: Sequence[subprocess.Popen], signum: int) -> None:
    for child in children:
        if child.poll() is not None:
            continue
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass


def _stop_children(children: Sequence[subprocess.Popen], timeout: float = 5.0) -> None:
    _forward_signal(children, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    for child in children:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            child.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    for child in children:
        if child.poll() is None:
            child.wait()


def launch_stack(
    *,
    port: int = DEFAULT_WILMER_PORT,
    with_litellm: bool = False,
    environ: Mapping[str, str] = os.environ,
) -> int:
    conflict = port_conflict(port)
    if conflict:
        hint = " On macOS, AirPlay Receiver commonly occupies 5000; try --port 5050." if port == 5000 else ""
        raise HybridRouterError(f"Wilmer port {port} is unavailable: {conflict}.{hint}")
    if with_litellm:
        conflict = port_conflict(DEFAULT_LITELLM_PORT)
        if conflict:
            raise HybridRouterError(
                f"LiteLLM port {DEFAULT_LITELLM_PORT} is unavailable: {conflict}. "
                "Stop the existing service or omit --with-litellm."
            )

    errors = validate_all()
    if errors:
        raise HybridRouterError("Configuration validation failed:\n- " + "\n- ".join(errors))

    child_env = os.environ.copy()
    child_env.update(environ)
    for name, default in MODEL_DEFAULTS.items():
        child_env.setdefault(name, default)

    children: list[subprocess.Popen] = []
    previous_handlers: dict[int, object] = {}
    with materialize_runtime_profile(environ=environ) as runtime_profile:
        try:
            if with_litellm:
                children.append(
                    subprocess.Popen(
                        build_litellm_command(),
                        cwd=REPO_ROOT,
                        env=child_env,
                        start_new_session=True,
                    )
                )
            children.append(
                subprocess.Popen(
                    build_wilmer_command(runtime_profile, port),
                    cwd=REPO_ROOT,
                    env=child_env,
                    start_new_session=True,
                )
            )

            def handle_signal(signum, _frame):
                _forward_signal(children, signum)

            for signum in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, handle_signal)

            while True:
                for child in children:
                    return_code = child.poll()
                    if return_code is not None:
                        return return_code
                time.sleep(0.2)
        except OSError as exc:
            raise HybridRouterError(f"Could not launch hybrid stack: {exc}") from exc
        finally:
            _stop_children(children)
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)


def _positive_port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 1 and 65535")
    return port


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate", help="validate the Wilmer profile and LiteLLM YAML")

    status_parser = subparsers.add_parser(
        "status",
        aliases=["health"],
        help="report service health and advertised models",
    )
    status_parser.add_argument("--port", type=_positive_port, default=DEFAULT_WILMER_PORT)
    status_parser.add_argument("--timeout", type=float, default=2.0)
    status_parser.add_argument("--json", action="store_true", dest="as_json")

    run_parser = subparsers.add_parser("run", help="launch Wilmer and optionally LiteLLM")
    run_parser.add_argument("--port", type=_positive_port, default=DEFAULT_WILMER_PORT)
    run_parser.add_argument(
        "--with-litellm",
        action="store_true",
        help="also launch LiteLLM from integrations/hybrid-router/litellm.yaml",
    )
    return parser


def _print_status(results: Iterable[ProbeResult], as_json: bool) -> None:
    results = list(results)
    if as_json:
        print(
            json.dumps(
                [
                    {
                        "name": item.name,
                        "url": item.url,
                        "state": item.state,
                        "models": list(item.models),
                        "detail": item.detail,
                    }
                    for item in results
                ],
                indent=2,
            )
        )
        return
    for item in results:
        models = ", ".join(item.models) if item.models else "none reported"
        suffix = f" - {item.detail}" if item.detail else ""
        print(f"{item.name:8} {item.state:5} {item.url} | models: {models}{suffix}")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            errors = validate_all()
            if errors:
                for error in errors:
                    print(f"ERROR: {error}", file=sys.stderr)
                return 1
            print("Hybrid profile and LiteLLM config are valid.")
            return 0
        if args.command in ("status", "health"):
            results = collect_status(args.port, timeout=args.timeout)
            _print_status(results, args.as_json)
            return 0 if all(item.available for item in results) else 1
        if args.command == "run":
            return launch_stack(port=args.port, with_litellm=args.with_litellm)
    except HybridRouterError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
