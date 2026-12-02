#!/usr/bin/env bash
# Build dsa_gpu_bench.
#   GDRCOPY_HOME   GDRCopy source/install dir (uses $GDRCOPY_HOME/include and $GDRCOPY_HOME/{lib,src});
#                  default: system install (gdrapi.h under /usr/include or /usr/local/include)
#   OUT            output binary (default <this dir>/build/dsa_gpu_bench)
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OUT=${OUT:-$SCRIPT_DIR/build/dsa_gpu_bench}

CFLAGS=(-O2 -march=native -Wall -Wextra)
LDFLAGS=()
if [[ -n "${GDRCOPY_HOME:-}" ]]; then
    CFLAGS+=(-I"$GDRCOPY_HOME/include")
    for d in "$GDRCOPY_HOME/lib" "$GDRCOPY_HOME/lib64" "$GDRCOPY_HOME/src"; do
        [[ -e "$d/libgdrapi.so" ]] && LDFLAGS+=(-L"$d" -Wl,-rpath,"$d")
    done
fi

missing=()
echo '#include <gdrapi.h>' | gcc -E "${CFLAGS[@]}" -x c - >/dev/null 2>&1 || missing+=("gdrapi.h (GDRCopy; set GDRCOPY_HOME)")
echo '#include <numa.h>' | gcc -E -x c - >/dev/null 2>&1 || missing+=("numa.h (apt install libnuma-dev)")
echo '#include <linux/idxd.h>' | gcc -E -x c - >/dev/null 2>&1 || missing+=("linux/idxd.h (apt install linux-libc-dev)")
if ((${#missing[@]})); then
    printf 'ERROR: missing build dependency: %s\n' "${missing[@]}" >&2
    exit 1
fi

mkdir -p "$(dirname "$OUT")"
gcc "${CFLAGS[@]}" -o "$OUT" "$SCRIPT_DIR/dsa_gpu_bench.c" "${LDFLAGS[@]}" -lgdrapi -lnuma -lpthread -ldl
echo "built $OUT"
