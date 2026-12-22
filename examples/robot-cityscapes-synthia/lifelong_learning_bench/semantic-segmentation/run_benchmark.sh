#!/usr/bin/env bash
# Run the robot-cityscapes-synthia example on macOS, Linux or Colab (use WSL on Windows).
#
# Why this wrapper instead of plain `ianvs -f ...`:
#   Sedna's LifelongLearning.update() joins DATA_PATH_PREFIX (default /home/data)
#   onto the previous round's knowledge-base index. Ianvs core compensates for
#   that (core/.../sedna_lifelong_learning.py) only when the index path is
#   ABSOLUTE, i.e. when the workspace is absolute. A relative workspace makes
#   round 1+ silently lose index.pkl. This script passes an absolute workspace
#   and absolute dataset paths through temporary copies of the YAMLs.
#
# Optional environment variables (all absolute paths):
#   IANVS_WORKSPACE    where results are written
#                      (default: <repo>/ianvs-workspace/mdil-ss/lifelong_learning_bench)
#   IANVS_DATASET_DIR  directory containing mdil-ss/ (default: <repo>/dataset)
#   IANVS_TRAIN_INDEX / IANVS_TEST_INDEX
#                      use these index files instead of the ones named in testenv.yaml
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"   # repo root; YAML paths are relative to it
cd "$ROOT"

command -v ianvs >/dev/null 2>&1 || { echo "ianvs not found; install it first (see README)." >&2; exit 1; }

# The installed Ianvs core must be at least as new as this checkout's lifelong-learning core.
PY="$(command -v python3 || command -v python || true)"
if [ -n "$PY" ]; then
  CORE_DIR="$(cd / && "$PY" -c 'import core, os; print(os.path.dirname(core.__file__))' 2>/dev/null || true)"
  if [ -n "$CORE_DIR" ] && [ ! -f "$CORE_DIR/testcasecontroller/algorithm/paradigm/sedna_lifelong_learning.py" ]; then
    echo "The installed Ianvs core ($CORE_DIR) is older than this checkout." >&2
    echo "Install this checkout first:  python -m pip install -e \"$ROOT\"" >&2
    exit 1
  fi
fi

WS="${IANVS_WORKSPACE:-$ROOT/ianvs-workspace/mdil-ss/lifelong_learning_bench}"
DS="${IANVS_DATASET_DIR:-$ROOT/dataset}"
for pair in "IANVS_WORKSPACE:$WS" "IANVS_DATASET_DIR:$DS" \
            "IANVS_TRAIN_INDEX:${IANVS_TRAIN_INDEX:-/}" "IANVS_TEST_INDEX:${IANVS_TEST_INDEX:-/}"; do
  case "${pair#*:}" in /*) ;; *) echo "${pair%%:*} must be an absolute path (got: ${pair#*:})" >&2; exit 1;; esac
done

TMP_DIR="$(mktemp -d)"            # portable: works with GNU and BSD mktemp
trap 'rm -rf "$TMP_DIR"' EXIT
esc() { printf '%s' "$1" | sed -e 's/[&#\\]/\\&/g'; }

# Temporary copies of the YAMLs with absolute paths; the committed files stay untouched.
sed "s#\"\./dataset/#\"$(esc "$DS")/#" "$SCRIPT_DIR/testenv/testenv.yaml" > "$TMP_DIR/testenv.yaml"
if [ -n "${IANVS_TRAIN_INDEX:-}" ]; then
  sed -i.bak -E "s#^( *train_index:).*#\1 \"$(esc "$IANVS_TRAIN_INDEX")\"#" "$TMP_DIR/testenv.yaml"
fi
if [ -n "${IANVS_TEST_INDEX:-}" ]; then
  sed -i.bak -E "s#^( *test_index:).*#\1 \"$(esc "$IANVS_TEST_INDEX")\"#" "$TMP_DIR/testenv.yaml"
fi
sed -e "s#^  workspace:.*#  workspace: \"$(esc "$WS")\"#" \
    -e "s#^  testenv:.*#  testenv: \"$(esc "$TMP_DIR")/testenv.yaml\"#" \
    "$SCRIPT_DIR/benchmarkingjob.yaml" > "$TMP_DIR/benchmarkingjob.yaml"

# Guard against silent no-op substitutions (e.g. if the YAML indentation changes).
grep -qF "  workspace: \"$WS\"" "$TMP_DIR/benchmarkingjob.yaml" \
  || { echo "could not set the absolute workspace in the temporary benchmarkingjob.yaml" >&2; exit 1; }
grep -qF "  testenv: \"$TMP_DIR/testenv.yaml\"" "$TMP_DIR/benchmarkingjob.yaml" \
  || { echo "could not point the temporary benchmarkingjob.yaml at the rewritten testenv.yaml" >&2; exit 1; }

# Fail early with a readable message instead of a deep Ianvs traceback.
missing=0
while IFS= read -r f; do
  if [ ! -f "$f" ]; then echo "dataset index not found: $f" >&2; missing=1; fi
done < <(sed -n -E 's/^ *(train|test)_index: *"(.*)".*/\2/p' "$TMP_DIR/testenv.yaml")
if [ "$missing" -ne 0 ]; then
  echo "Set IANVS_DATASET_DIR (folder containing mdil-ss/) or IANVS_TRAIN_INDEX / IANVS_TEST_INDEX." >&2
  exit 1
fi

ianvs -f "$TMP_DIR/benchmarkingjob.yaml" "$@"
