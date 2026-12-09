# CMS Project Presentation

Beamer deck for the CMS / transformer cell-tracking project.

## Build

```bash
make -C beamer
# or, with the post-build error check:
beamer/scripts/compile_slides.sh
```

Requires `latexmk`, a LaTeX installation with Beamer, and `pdfinfo` from
poppler. The compiled deck is tracked as `beamer/main.pdf`.

## Layout

- `beamer/main.tex` — deck entry point
- `beamer/slides/` — slide sources
- `beamer/assets/` — figures and vendored assets
- `beamer/scripts/compile_slides.sh` — build and LaTeX-error check

## Figure generators

The deck-only figure generators live in the benchmarking repository under
`benchmark_attn/analysis/` and write into `beamer/assets/` through their
`--out-dir` option:

- `generate_mask_construction_panel.py`
- `generate_talk_component_ratio_b64.py`
- `generate_talk_training_step_shares.py`
