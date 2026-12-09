#!/usr/bin/env bash
# Compile the Beamer deck and fail loudly on LaTeX errors.
#
# Run this after every edit to slides/*.tex (and after replacing a figure
# the deck consumes): stale PDFs have repeatedly shown old content because
# the deck was not rebuilt. `make` rebuilds main.pdf only when a slide,
# theme, asset, font, or report figure changed, so this is cheap when
# nothing relevant changed.
#
# Usage:
#   scripts/compile_slides.sh
#
# Exits non-zero when latexmk fails or main.log contains a LaTeX error.
set -euo pipefail

deck_directory="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$deck_directory"

make

page_count="$(pdfinfo main.pdf | awk '/^Pages:/ {print $2}')"
error_count="$(grep -c '^!' main.log || true)"

printf 'main.pdf: %s pages, %s LaTeX errors\n' "$page_count" "$error_count"

if [ "$error_count" -ne 0 ]; then
  echo 'LaTeX errors found in main.log:' >&2
  grep -n '^!' main.log >&2
  exit 1
fi
