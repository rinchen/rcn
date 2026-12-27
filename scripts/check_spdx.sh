#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Joey Stanford
#
# Verify that all tracked Rust, shell, and Python source files carry the
# project's SPDX license and copyright headers.

set -euo pipefail

missing=0

while IFS= read -r file; do
  if ! head -n 5 "$file" | grep -q 'SPDX-License-Identifier: MIT'; then
    echo "missing SPDX-License-Identifier: $file" >&2
    missing=1
  fi
  if ! head -n 5 "$file" | grep -q 'Copyright (c) 2026 Joey Stanford'; then
    echo "missing copyright header: $file" >&2
    missing=1
  fi
done < <(git ls-files '*.rs' '*.sh' '*.py')

if [ "$missing" -ne 0 ]; then
  echo "SPDX header check failed." >&2
  exit 1
fi

echo "SPDX headers present in all tracked source files."
