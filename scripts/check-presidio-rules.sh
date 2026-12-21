#!/usr/bin/env bash
# Usage: bash check-presidio-rules.sh NAMESPACE [ORCHESTRATOR_POD]
# Reads Kubernetes status and calls only GET /health from the orchestrator.
set -euo pipefail
ns=${1:?Usage: bash check-presidio-rules.sh NAMESPACE [ORCHESTRATOR_POD]}
target=deployment/guardrails-orchestrator
if [[ -n ${2:-} ]]; then target="pod/$2"; fi
k=(kubectl -n "$ns")

echo "Namespace: $ns   Source: $target"
service=$("${k[@]}" get svc presidio-rules -o 'jsonpath={.spec.clusterIP}{" "}{.spec.ports[0].port}')
read -r vip port <<< "$service"
if [[ -z "$vip" || "$vip" == None || -z "$port" ]]; then
    echo "Expected the presidio-rules ClusterIP Service" >&2
    exit 1
fi
pods=$("${k[@]}" get pods -l app.kubernetes.io/component=presidio-rules -o 'jsonpath={range .items[*]}{.status.podIP}{" "}{end}')
read -r -a ips <<< "$pods"
if (( ${#ips[@]} == 0 )); then echo 'No presidio-rules Pod IPs found' >&2; fi

# Keep readiness changes visible even during a failed connection attempt.
"${k[@]}" get endpointslices -l kubernetes.io/service-name=presidio-rules --watch \
    -o 'custom-columns=ENDPOINTSLICE:.metadata.name,PODS:.endpoints[*].targetRef.name,READY:.endpoints[*].conditions.ready' &
watch_pid=$!
trap 'kill "$watch_pid" 2>/dev/null || true; wait "$watch_pid" 2>/dev/null || true' EXIT

"${k[@]}" exec -i "$target" -c orchestrator -- python -u - "$vip" "$port" "${ips[@]}" <<'PY'
import http.client
import ipaddress
import os
import socket
import sys
import time

vip, port, *pods = sys.argv[1:]
port = int(port)
for addr in [vip, *pods]:
    ipaddress.ip_address(addr)

def dns():
    addresses = {info[4][0] for info in socket.getaddrinfo("presidio-rules", port, type=socket.SOCK_STREAM)}
    return "OK" if vip in addresses else "UNEXPECTED_IP"

def health(ip, dest_port):
    client = http.client.HTTPConnection(ip, dest_port, timeout=3)
    stage = "TCP"
    try:
        start = time.monotonic()
        client.connect()
        stage = "HTTP"
        tcp_ms = round((time.monotonic() - start) * 1000)
        client.request("GET", "/health", headers={"Host": f"presidio-rules:{port}", "Connection": "close"})
        return f"{client.getresponse().status}(tcp={tcp_ms}ms)"
    except (OSError, http.client.HTTPException) as exc:
        return f"{stage}/{type(exc).__name__}(errno={getattr(exc, 'errno', None)})"
    finally:
        client.close()

def check(name, func, *args):
    start = time.monotonic()
    try:
        status = func(*args)
    except (OSError, http.client.HTTPException) as exc:
        status = f"{type(exc).__name__}(errno={getattr(exc, 'errno', None)})"
    ms = round((time.monotonic() - start) * 1000)
    return f"{name}={status}/{ms}ms"

print("Source:", os.environ.get("HOSTNAME", "orchestrator"), "Target Pod IPs at start:", len(pods))
print("Run the test request now. Watching for 180 seconds. Times in UTC.")
end = time.monotonic() + 180
while time.monotonic() < end:
    stamp = time.strftime("%H:%M:%SZ", time.gmtime())
    results = [check("DNS", dns), check("Service", health, vip, port)]
    for i, ip in enumerate(pods, 1):
        results.append(check(f"Pod{i}", health, ip, 3000))
    print(stamp, *results)
    time.sleep(2)
PY
