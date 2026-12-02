#!/usr/bin/env bash
# Fails unless a directory holds exactly the wheels a release attests: abi3
# from 3.12, version-specific 3.14t and abi3t from 3.15.
set -euo pipefail
shopt -s nullglob

dir="${1:?usage: check-wheel-tags.sh DIR}"
status=0
for pattern in "*-cp312-abi3-*.whl" "*-cp314-cp314t-*.whl" "*-cp315-abi3.abi3t-*.whl"; do
    matches=("$dir"/$pattern)
    if [ "${#matches[@]}" -ne 1 ]; then
        echo "::error::expected one $pattern wheel in $dir, found ${#matches[@]}"
        status=1
    fi
done
wheels=("$dir"/*.whl)
if [ "${#wheels[@]}" -ne 3 ]; then
    echo "::error::expected three wheels in $dir, found: ${wheels[*]##*/}"
    status=1
fi
exit "$status"
