# Project page

Open `index.html` directly in a browser to preview the page. Keep `assets/` beside it.

## Updating the figures

The page reads `assets/figures.js` so the charts work offline. After changing the
source files in `assets/figures/`, run this from the repository root to rebuild
the bundle.

```bash
uv run --no-project python - <<'PY'
from base64 import b64encode
from pathlib import Path

assets = Path("docs/project/assets")
src = assets / "figures"
lines = [
    "// Chart data and forecast PNG for index.html, usable directly from disk.",
    "window.miniwxFigures = {",
]
for name in ("runs", "loss", "z500", "chart", "forecast"):
    data = (src / f"{name}.json").read_text(encoding="utf-8")
    lines.append(f"  {name}: {data},")
png = b64encode((src / "forecast.png").read_bytes()).decode("ascii")
lines.extend([f'  sprite: "data:image/png;base64,{png}"', "};", ""])
(assets / "figures.js").write_text("\n".join(lines), encoding="utf-8")
PY
```

Reload `index.html` and play both animations. Commit the updated `figures.js`
alongside the changed source files.
