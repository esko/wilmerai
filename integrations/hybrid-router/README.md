# Hybrid Router Integration

This integration runs Wilmer on top of a local oMLX server (`:8000`) and an
optional LiteLLM proxy (`:4000`). Wilmer defaults to `:5000`. The canonical
profile lives in `Public/Configs`; the launcher copies it to a private temporary
directory and injects credentials only for the lifetime of the process.

Client-visible workflows:

- `local-fast`, `local-code`, `local-heavy`: force an oMLX alias
- `remote-cheap`, `remote-strong`: force a LiteLLM alias
- `cheap-code`: local-code only
- `balanced-code`: local-code draft, remote-cheap review/finalization
- `best-code`: local-heavy draft, remote-strong critique/finalization

Using `hybrid-router` without a workflow suffix invokes Wilmer's semantic
router. Sensitive/private requests stay local, ordinary coding uses
`local-code`, difficult long-context work uses `remote-strong`, and ordinary
general requests use `remote-cheap`.

## Setup

Install the optional proxy dependency:

```bash
python -m pip install -r requirements-hybrid-router.txt
```

Export values based on `.env.example`. Secrets are read only from the
environment. Checked-in Wilmer endpoints contain `env:...` sentinels; the
launcher resolves them in a private temporary config and deletes it on exit.

```bash
export OMLX_API_KEY="..."
export LITELLM_MASTER_KEY="sk-..."
export OPENAI_API_KEY="..."
export OPENROUTER_API_KEY="..."
```

The default remote models are `openai/gpt-4.1-mini` and `openai/gpt-4.1`.
Override them with
`HYBRID_REMOTE_CHEAP_MODEL` and `HYBRID_REMOTE_STRONG_MODEL`.

## Operate

```bash
python Scripts/hybrid_router.py validate
python Scripts/hybrid_router.py status
python Scripts/hybrid_router.py run --with-litellm
```

Fish users can start oMLX, LiteLLM, and Wilmer together:

```fish
integrations/hybrid-router/start-stack.fish
```

Arguments are forwarded to the Python launcher, so
`integrations/hybrid-router/start-stack.fish --port 5050` handles the common
macOS port conflict.

`status` (also available as `health`) sends `OMLX_API_KEY` and
`LITELLM_MASTER_KEY` as bearer tokens when set, and reports advertised model
IDs without printing either key.

Wilmer keeps the recovered-plan default port `5000`. On macOS, AirPlay Receiver
may reserve that port. The launcher reports the conflict before starting; use:

```bash
python Scripts/hybrid_router.py status --port 5050
python Scripts/hybrid_router.py run --with-litellm --port 5050
```

Signals sent to the launcher are forwarded to Wilmer and LiteLLM. The launcher
then waits for and cleans up both child process groups and its temporary config.

## Client Configuration

Point Codex, OpenCode, or another OpenAI-compatible client at:

```text
base_url = http://localhost:5000/v1
api_key = anything
model = balanced-code
```

When using the single configured Wilmer user, both `balanced-code` and
`hybrid-router:balanced-code` are accepted model forms.
