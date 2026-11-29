# YourLittleStep

Desktop (Windows): panoramy 360 JPEG → dollhouse, pomiary, wirtualny spacer, eksport web.

Plan i status: [docs/PLAN.md](docs/PLAN.md)

## Dev
```
cd viewer && npm ci && npm run build && cd ..   # viewer → src/yourlittlestep/viewer_dist
uv sync
uv run yourlittlestep
uv run pytest            # Linux bez GPU: xvfb-run + QT_QPA_PLATFORM=xcb
```
Konwencje geometrii (świat w metrach, Z w górę, podłoga z=0, orientacja panoram): `src/yourlittlestep/geometry.py`.

## SfM (pozycje zdjęć)
- w aplikacji: **Przetwarzanie → Przetwórz (F5)**; liczy w osobnym procesie, można anulować (Esc)
- CLI: `uv run python -m yourlittlestep.sfm <folder_jpg> out.json --height 1.29 [--spawn]`
- `.exe`: `YourLittleStep.exe --sfm-cli <folder_jpg> out.json --height 1.29`
- bramka jakości: `python tests/regression/check_sfm.py out.json` (CI na Release `1`)
Build `.exe`: GitHub Actions → workflow `build-windows` → artefakt `YourLittleStep-win64`.
