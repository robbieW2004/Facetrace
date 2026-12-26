"""Write the gallery page. It is one local file and loads nothing from outside."""

import os
from html import escape
from pathlib import Path
from urllib.parse import quote

_LABELS = {
    "repaired": "Repaired",
    "partial": "Partial",
    "preview": "Preview only",
    "failed": "Nothing found",
    "intact": "Intact",
}

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recovered images</title>
<style>
:root {{ color-scheme: dark; --bg: #16181c; --card: #1f2227; --line: #33373e; --text: #e6e8eb; --dim: #9aa1ab; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--text); font: 15px/1.45 system-ui, sans-serif; }}
header {{ position: sticky; top: 0; z-index: 1; padding: 14px 20px; background: var(--bg); border-bottom: 1px solid var(--line); }}
h1 {{ margin: 0 0 10px; font-size: 18px; }}
button {{ font: inherit; color: var(--text); background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 5px 11px; margin: 0 4px 4px 0; cursor: pointer; }}
button[aria-pressed=true] {{ background: var(--text); color: var(--bg); }}
main {{ display: grid; gap: 16px; padding: 20px; grid-template-columns: repeat(auto-fill, minmax(min(270px, 100%), 1fr)); }}
article {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px; overflow: hidden; }}
article[hidden] {{ display: none; }}
.pic {{ display: flex; align-items: center; justify-content: center; height: 210px; background: #0d0e10; color: var(--dim); }}
.pic img {{ max-width: 100%; max-height: 100%; }}
.info {{ padding: 11px 13px; }}
.name {{ font-weight: 600; overflow-wrap: anywhere; }}
.meta, li {{ color: var(--dim); font-size: 13px; }}
ul {{ margin: 6px 0 0; padding-left: 17px; }}
a {{ color: #8ab8ff; }}
.tag {{ font-weight: 600; }}
.repaired .tag {{ color: #6fd39b; }} .partial .tag {{ color: #f0b957; }} .preview .tag {{ color: #8ab8ff; }}
.failed .tag {{ color: #f2857b; }} .intact .tag {{ color: var(--dim); }}
</style>
</head>
<body>
<header>
<h1>Recovered images</h1>
<div>{buttons}</div>
</header>
<main>
{cards}
</main>
<script>
const buttons = document.querySelectorAll("button");
buttons.forEach(b => b.onclick = () => {{
  buttons.forEach(o => o.setAttribute("aria-pressed", o === b));
  document.querySelectorAll("article").forEach(a => {{
    a.hidden = b.dataset.show !== "all" && !a.classList.contains(b.dataset.show);
  }});
}});
</script>
</body>
</html>
"""


def _link(target: str, out_dir: Path) -> str:
    """Relative URL where possible, so the output folder can be moved."""
    path = Path(target).resolve()
    try:
        return quote(os.path.relpath(path, out_dir.resolve()).replace(os.sep, "/"))
    except ValueError:  # other drive on Windows
        return path.as_uri()


def _card(row: dict, out_dir: Path) -> str:
    # File names come from the evidence and may contain anything.
    name = escape(row["name"])
    links = [escape(_link(i, out_dir), quote=True) for i in row["images"]]
    if row["thumb"]:
        thumb = escape(_link(row["thumb"], out_dir), quote=True)
        picture = f'<a class="pic" href="{links[0]}" target="_blank"><img src="{thumb}" alt="{name}" loading="lazy"></a>'
    else:
        picture = '<div class="pic">No picture</div>'
    meta = f'<span class="tag">{_LABELS[row["status"]]}</span>'
    if row["width"]:
        meta += f' &middot; {row["width"]} x {row["height"]}'
    if row["status"] != "failed" and row["recovered"] < 0.995:
        meta += f' &middot; {row["recovered"]:.0%} of the area'
    notes = "".join(f"<li>{escape(n)}</li>" for n in row["notes"])
    extra = " ".join(
        f'<a href="{link}" target="_blank">extra {i}</a>' for i, link in enumerate(links[1:], 1)
    )
    return (
        f'<article class="{row["status"]}">{picture}<div class="info"><div class="name">{name}</div>'
        f'<div class="meta">{meta}</div>'
        + (f"<ul>{notes}</ul>" if notes else "")
        + (f'<div class="meta">Also found: {extra}</div>' if extra else "")
        + "</div></article>"
    )


def write_gallery(rows, out_dir: Path) -> Path:
    counts = {status: sum(r["status"] == status for r in rows) for status in _LABELS}
    buttons = f'<button data-show="all" aria-pressed="true">All {len(rows)}</button>' + "".join(
        f'<button data-show="{status}" aria-pressed="false">{label} {counts[status]}</button>'
        for status, label in _LABELS.items()
        if counts[status]
    )
    order = list(_LABELS)
    ranked = sorted(rows, key=lambda r: order.index(r["status"]))
    page = _PAGE.format(buttons=buttons, cards="\n".join(_card(r, out_dir) for r in ranked))
    target = out_dir / "index.html"
    # Undecodable bytes in file names from the card must not stop the report.
    target.write_text(page, encoding="utf-8", errors="replace")
    return target
