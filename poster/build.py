"""Build a poster: poster/<name>/<name>.md -> <name>.html (Pandoc, via Quarto) -> <name>.pdf (headless Chrome).

    uv run --with matplotlib python poster/figures.py   # the figures (SVG), from the data in this repo
    uv run python poster/build.py values               # A2 landscape

Each poster is <name>.md (content: three ::: {.col} blocks) and <name>.css (page size, layout, type). The page size
comes from the CSS (@page); the preview PNG is the page at 96 dpi.
"""
import json, re, subprocess, sys
from pathlib import Path

POSTERS = Path(__file__).parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def fill(d, name):
    """<name>.md with {{key}} placeholders filled from <name>/numbers.json (written by the figure script), if any."""
    md = (d / f"{name}.md").read_text()
    keys = set(re.findall(r"{{(\w+)}}", md))
    if not keys:
        return md
    numbers = json.loads((d / "numbers.json").read_text())
    if missing := keys - set(numbers):
        sys.exit(f"{name}.md uses {sorted(missing)}, not in numbers.json")
    return re.sub(r"{{(\w+)}}", lambda m: str(numbers[m.group(1)]), md)


def build(name):
    d = POSTERS / name
    body = subprocess.run(["quarto", "pandoc", "-f", "markdown", "-t", "html"], input=fill(d, name),
                          capture_output=True, text=True, check=True).stdout
    css = (d / f"{name}.css").read_text()
    w, h = (float(x) for x in re.search(r"@page\s*{\s*size:\s*([\d.]+)mm\s+([\d.]+)mm", css).groups())
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{name}</title>
<link rel="stylesheet" href="{name}.css"></head><body>
{body}
</body></html>"""
    (d / f"{name}.html").write_text(html)
    url = (d / f"{name}.html").resolve().as_uri()
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=4000",
                    f"--print-to-pdf={d / (name + '.pdf')}", url], check=True, capture_output=True)
    px = (round(w / 25.4 * 96), round(h / 25.4 * 96))
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=4000",
                    f"--window-size={px[0]},{px[1]}", f"--screenshot={d / 'preview.png'}", url], check=True, capture_output=True)
    print(f"wrote {name}.html, {name}.pdf ({w:.0f} x {h:.0f} mm), preview.png")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "values")
