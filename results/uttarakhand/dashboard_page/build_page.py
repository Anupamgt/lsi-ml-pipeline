"""Fill the map gallery in index.html with uploaded image URLs.

    python uttarakhand/dashboard_page/build_page.py urls.json > index.built.html

``urls.json`` maps figure stem (e.g. ``UK_Z01_FR_LSI_primary``) to its ``/_blob/<id>`` URL.
The first susceptibility map is shown; the rest are ``hidden`` and lazy-loaded.
"""

import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(urls_path: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    urls = json.loads(Path(urls_path).read_text(encoding="utf-8"))
    page = (HERE / "index.html").read_text(encoding="utf-8")
    picker = re.search(r'<select[^>]*id="map-pick".*?</select>', page, re.S).group(0)
    options = re.findall(r'<option value="([^"]+)">([^<]+)</option>', picker)
    figs = []
    for i, (stem, label) in enumerate(options):
        if stem not in urls:
            raise SystemExit(f"no uploaded image for {stem}")
        alt = html.escape(f"Map: {html.unescape(label)}")
        figs.append(
            f'<figure data-map="{stem}"{"" if i == 0 else " hidden"}>'
            f'<img src="{urls[stem]}" alt="{alt}" loading="{"eager" if i == 0 else "lazy"}">'
            f"</figure>")
    sys.stdout.write(page.replace("{{FIGURES}}", "\n    ".join(figs)))


if __name__ == "__main__":
    main(sys.argv[1])
