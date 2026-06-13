#!/usr/bin/env fish

set script_dir (dirname (status --current-filename))
set repo_root (realpath "$script_dir/../..")
set python "$repo_root/.venv/bin/python"

if not test -x "$python"
    echo "Missing $python"
    echo "Create the environment and install requirements.txt plus requirements-hybrid-router.txt."
    exit 1
end

for required_key in LITELLM_MASTER_KEY OPENAI_API_KEY
    if not set -q $required_key
        echo "$required_key is not set"
        exit 1
    end
end

if not set -q OMLX_API_KEY
    echo "Warning: OMLX_API_KEY is not set; authenticated oMLX requests will fail."
end

echo "Starting oMLX..."
omlx start
or exit $status

echo "Starting LiteLLM and WilmerAI..."
echo "oMLX:    http://127.0.0.1:8000"
echo "LiteLLM: http://127.0.0.1:4000"

exec "$python" "$repo_root/Scripts/hybrid_router.py" run --with-litellm $argv
