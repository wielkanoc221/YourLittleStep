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
Konwencja orientacji: yaw=0 → środek equirect (u=0.5), +yaw → w prawo.
Build `.exe`: GitHub Actions → workflow `build-windows` → artefakt `YourLittleStep-win64`.
