#!/usr/bin/env bash
# One request through the orchestrator. Run from a client with access to the Service.
set -u
base=${1:?Usage: bash check-chat.sh http://guardrails-orchestrator.NAMESPACE:8080 [MODEL] [true|false]}
model=${2:-openai/gpt-5.4-nano}
stream=${3:-false}
if [[ "$stream" != true && "$stream" != false ]]; then
    printf 'Expected true or false for stream\n' >&2
    exit 2
fi
if [[ ! "$model" =~ ^[a-zA-Z0-9._:/-]+$ ]]; then
    printf 'Invalid model name\n' >&2
    exit 2
fi
id="test-$(date -u +%Y%m%dT%H%M%SZ)-$$"
printf 'request_id=%s start=%s stream=%s\n' "$id" "$(date -u +%FT%TZ)" "$stream"
curl -sS --compressed --no-buffer --max-time 150 "${base%/}/v1/chat/completions" \
    -H 'Content-Type: application/json' -H 'X-Session-Id: test-session' -H "X-Request-Id: $id" \
    -w '\nHTTP=%{http_code} bytes=%{size_download} client=%{local_ip}:%{local_port} dns=%{time_namelookup} connect=%{time_connect} first=%{time_starttransfer} total=%{time_total}\n' \
    -d '{"model":"'"$model"'","messages":[{"role":"user","content":"what model are you?"}],"stream":'"$stream"'}'
rc=$?
printf 'curl_exit=%d end=%s\n' "$rc" "$(date -u +%FT%TZ)"
exit "$rc"
