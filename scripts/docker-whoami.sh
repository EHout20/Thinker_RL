#!/usr/bin/env bash
# Shows Docker client context and which registries you have saved logins for.
# Does not print passwords. Run on your Mac (host), not inside the container.

set -e
echo "=== docker version ==="
docker version --format '{{.Client.Version}}' 2>/dev/null || docker --version

echo ""
echo "=== docker context (active) ==="
docker context show 2>/dev/null || true
docker info 2>/dev/null | grep -iE '^( Name|Username|Registry)' || true

echo ""
echo "=== config.json: registry hostnames you have logged into ==="
CFG="${HOME}/.docker/config.json"
if [[ -f "$CFG" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$CFG" <<'PY'
import json, sys
path = sys.argv[1]
with open(path) as f:
    d = json.load(f)
auths = d.get("auths") or {}
for host in sorted(auths.keys()):
    print(" ", host or "(default index)")
PY
  else
    grep -E '^\s*"[^"]+"' "$CFG" | head -20 || cat "$CFG"
  fi
else
  echo "  (no $CFG — run: docker login)"
fi

echo ""
echo "To log in to Docker Hub: docker login"
echo "To see Hub username after login: docker info 2>/dev/null | grep -i Username"
