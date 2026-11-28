#!/bin/sh
# usage: docker/smoke.sh IMAGE
#
# Runs Person Recognition on the CPU in IMAGE, restarts it from its volume,
# and stops it, checking the entrypoint's choices and exit statuses on the
# way. The release workflow runs it on amd64 and arm64.
set -eu

image="$1"
name="lumi-smoke-$$"
volume="lumi-smoke-$$"

cleanup() {
    docker rm -f "$name" >/dev/null 2>&1 || true
    docker volume rm "$volume" >/dev/null 2>&1 || true
}
trap cleanup EXIT

fail() {
    echo "smoke: $*" >&2
    docker logs "$name" 2>&1 | tail -n 50 >&2 || true
    exit 1
}

# Prints the models of the running node as "id phase backend" lines.
models() {
    docker exec "$name" lumi status --json 2>/dev/null | python3 -c '
import json, sys
status = json.load(sys.stdin)
for model in status.get("models", []):
    print(model["id"], model["phase"], model["backend"])
'
}

wait_ready() {
    for _ in $(seq 240); do
        state="$(models || true)"
        case "$state" in
            *" failed "*) fail "a model failed: $state" ;;
        esac
        if [ -n "$state" ] && ! printf '%s\n' "$state" | grep -v -q " ready "; then
            printf '%s\n' "$state"
            return 0
        fi
        if [ "$(docker inspect -f '{{.State.Running}}' "$name")" != true ]; then
            fail "the container stopped"
        fi
        sleep 5
    done
    fail "models not ready after 20 minutes: $state"
}

status=0
docker run --rm -e LUMI_CAPABILITIES=face,nope "$image" >/dev/null 2>&1 || status=$?
[ "$status" = 2 ] || fail "an unknown capability exited with $status, want 2"
status=0
docker run --rm -e LUMI_RUNTIME=cuda "$image" >/dev/null 2>&1 || status=$?
[ "$status" != 0 ] || fail "cuda without an NVIDIA driver started"

docker volume create "$volume" >/dev/null
docker run -d --name "$name" --hostname Smoke-Host -v "$volume:/lumi" \
    -e LUMI_CAPABILITIES=face -e LUMI_DISCOVERY=off \
    "$image" >/dev/null
state="$(wait_ready)"
[ "$state" = "yunet-sface ready cpu" ] || fail "unexpected models: $state"
docker logs "$name" 2>&1 | grep -q "^lumi: runtime cpu$" || fail "the runtime is not logged"
docker exec "$name" grep -q '^node_name = "smoke-host"$' /lumi/lumi.toml \
    || fail "the node is not named after the host"

status=0
docker exec "$name" lumi update --yes >/dev/null 2>&1 || status=$?
[ "$status" != 0 ] || fail "lumi update ran inside the container"

# A restart reuses the volume: the settings are unchanged and the stale
# process ID file of the first run is removed.
docker restart "$name" >/dev/null
state="$(wait_ready)"
[ "$state" = "yunet-sface ready cpu" ] || fail "unexpected models after a restart: $state"

docker stop -t 30 "$name" >/dev/null
code="$(docker inspect -f '{{.State.ExitCode}}' "$name")"
[ "$code" = 0 ] || fail "lumid exited with $code after SIGTERM"
echo "smoke: ok"
