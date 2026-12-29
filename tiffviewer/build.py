"""Joins src/app.html, src/decoder.js and vendor/*.js into one file: tiffviewer.html.

    python tiffviewer/build.py

The decoder and its libraries are embedded as text and started as a Web Worker,
so the result also works when it is opened from disk without a server.
"""

from pathlib import Path

HERE = Path(__file__).parent
PARTS = ["vendor/pako_inflate.min.js", "vendor/UTIF.js", "vendor/fzstd.js", "src/decoder.js"]


def main():
    blocks = []
    for part in PARTS:
        code = (HERE / part).read_text("utf-8")
        assert "</script" not in code.lower() and "<!--" not in code, part
        blocks.append(f'<script type="text/plain" data-file="{part}">\n{code}\n</script>')
    page = (HERE / "src/app.html").read_text("utf-8")
    assert page.count("<!-- libraries -->") == 1
    out = HERE / "tiffviewer.html"
    out.write_text(page.replace("<!-- libraries -->", "\n".join(blocks)), "utf-8")
    print(f"{out} ({out.stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
