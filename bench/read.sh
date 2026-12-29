#!/usr/bin/env bash
# Preview shim: the dashboard lives in ../bench-dash; index.html here is a copy of the one there.
set -euo pipefail
cd ../bench-dash
exec bash read.sh
