"""Build the Medium twin of the blog post (blog/README.md -> blog/medium/).

Medium has no tables, no math and no relative image paths, so this script:
  * renders every Markdown table to a PNG (headless Edge or Chrome) and puts its caption under it,
  * renders every ```math block to a PNG (matplotlib mathtext, Computer Modern),
  * copies every figure, numbering all images in reading order (images/01-figure-1.png, 02-table-1.png, ...),
  * drops HTML comments and turns escaped citations (\\[4\\]) into plain ones ([4]).

Outputs:
  blog/medium/README.md   the twin, viewable on GitHub as a preview of the Medium post
  blog/medium/paste.html  open in a browser, select all, copy, paste into the Medium editor.
                          Each image is a numbered placeholder: upload that file from blog/medium/images/
                          and move the italic line under it into Medium's caption field.
                          With --image-base URL (once the images are public), real <img> tags are used instead,
                          and Medium fetches them on paste.

Usage: python scripts/make_medium.py [--image-base https://raw.githubusercontent.com/<owner>/<repo>/main/blog/medium/images/]
Re-run after every change to blog/README.md.
"""
import argparse
import hashlib
import html
import os
import re
import shutil
import subprocess
import tempfile

import markdown
import matplotlib

matplotlib.use("Agg")
from matplotlib import rcParams  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.mathtext import math_to_image  # noqa: E402
from PIL import Image, ImageChops  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "blog", "README.md")
OUT = os.path.join(ROOT, "blog", "medium")
IMG = os.path.join(OUT, "images")
BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
]
BS = chr(92)

TABLE_CSS = """
body { margin: 0; background: #fff; font-family: "Segoe UI", -apple-system, Helvetica, Arial, sans-serif; }
table { border-collapse: collapse; margin: 16px; font-size: 15px; color: #1f1f1f; max-width: 780px; }
td:first-child, th { white-space: nowrap; }
th { font-weight: 600; text-align: left; border-bottom: 1.5px solid #1f1f1f; border-top: 1.5px solid #1f1f1f;
     padding: 7px 12px; vertical-align: bottom; }
td { padding: 6px 12px; border-bottom: 1px solid #e4e4e4; vertical-align: top; }
tr:last-child td { border-bottom: 1.5px solid #1f1f1f; }
.r { text-align: right; font-variant-numeric: tabular-nums; } .c { text-align: center; }
code { font-family: Consolas, Menlo, monospace; font-size: 13.5px; background: #f3f3f1; padding: 1px 4px; border-radius: 3px; }
"""


def inline_md(text):
    out = markdown.markdown(text.strip())
    return re.sub(r"^<p>(.*)</p>$", r"\1", out, flags=re.S)


def find_browser():
    for b in [os.environ.get("BROWSER_BIN")] + BROWSERS:
        if b and os.path.exists(b):
            return b
    raise SystemExit("No Edge/Chrome found; set BROWSER_BIN to a Chromium-based browser.")


def autocrop(path, pad=24):
    im = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    if bbox:
        l, t, r, b = bbox
        im = im.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, im.width), min(b + pad, im.height)))
    im.save(path)


def render_table(lines, path, browser):
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
    head, align, body = rows[0], rows[1], rows[2:]
    cls = ["r" if a.endswith(":") and not a.startswith(":") else "c" if a.startswith(":") and a.endswith(":") else ""
           for a in align]
    th = "".join(f'<th class="{c}">{inline_md(h)}</th>' for h, c in zip(head, cls))
    trs = "".join("<tr>" + "".join(f'<td class="{c}">{inline_md(x)}</td>' for x, c in zip(r, cls)) + "</tr>"
                  for r in body)
    page = f"<!DOCTYPE html><meta charset='utf-8'><style>{TABLE_CSS}</style><table><tr>{th}</tr>{trs}</table>"
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "t.html")
        with open(src, "w", encoding="utf-8") as f:
            f.write(page)
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=3",
                        "--window-size=1100,1600", f"--screenshot={os.path.abspath(path)}",
                        "file:///" + src.replace(BS, "/")], check=True, capture_output=True)
    autocrop(path)


EQ_CANVAS = 2720


def render_math(tex, path):
    tex = tex.strip().replace(BS + "tfrac", BS + "frac")
    for k in ("Bigg", "Big", "bigg", "big"):  # mathtext has no sizing commands
        for d in "[]()":
            tex = tex.replace(BS + k + d, d)
    rcParams["mathtext.fontset"] = "cm"
    math_to_image(f"${tex}$", path, prop=FontProperties(size=15), dpi=400)
    im = Image.open(path).convert("RGB")
    # a fixed 2720 px canvas (4x Medium's ~680 px column): every equation is shown at the same text size, sharply
    w = max(EQ_CANVAS, im.width + 160)
    canvas = Image.new("RGB", (w, im.height + 110), "white")
    canvas.paste(im, ((w - im.width) // 2, 55))
    canvas.save(path)


def convert(image_base):
    browser = find_browser()
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(IMG)
    src = open(SRC, encoding="utf-8").read()
    src = re.sub(r"<!--.*?-->\n?", "", src, flags=re.S)
    lines = src.split("\n")

    md, images = [], []  # images: (file, caption)
    n = 0

    def add_image(kind, maker, caption, ext=".png"):
        nonlocal n
        n += 1
        name = f"{n:02d}-{kind}{ext}"
        maker(os.path.join(IMG, name))
        images.append(name)
        md.append(f"![{caption or kind}](images/{name})")
        md.append("")
        if caption:
            md.append(f"*{caption}*")
            md.append("")

    i = 0
    pending_caption = None  # table captions come before the table in the source
    while i < len(lines):
        line = lines[i]
        cap = re.match(r"^\*((Table|Figure) \d+:.*)\*$", line)
        if cap and cap.group(2) == "Table":
            pending_caption = cap.group(1)
            i += 1
            continue
        if line.startswith("```math"):
            j = lines.index("```", i + 1)
            k = sum(1 for x in images if "equation" in x) + 1
            add_image(f"equation-{k}", lambda p, t="\n".join(lines[i + 1:j]): render_math(t, p), None)
            i = j + 1
            continue
        if line.startswith("```"):
            j = lines.index("```", i + 1)
            md.extend(["```"] + lines[i + 1:j] + ["```"])
            i = j + 1
            continue
        if line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            num = re.match(r"Table (\d+)", pending_caption or "")
            kind = f"table-{num.group(1)}" if num else "table"
            add_image(kind, lambda p, t=lines[i:j]: render_table(t, p, browser), pending_caption)
            pending_caption = None
            i = j
            continue
        m = re.match(r"^!\[[^\]]*\]\((figures/[^)]+)\)$", line) or re.search(r'<img src="(figures/[^"]+)"', line)
        if m:
            # the figure caption follows the image, after one blank line
            caption, skip = None, 1
            for k in (i + 1, i + 2):
                c = re.match(r"^\*((Figure) \d+:.*)\*$", lines[k]) if k < len(lines) else None
                if c:
                    caption, skip = c.group(1), k - i + 1
                    break
            num = re.match(r"Figure (\d+)", caption or "")
            kind = f"figure-{num.group(1)}" if num else "figure"
            fig = os.path.join(ROOT, "blog", m.group(1))
            add_image(kind, lambda p, f=fig: shutil.copyfile(f, p), caption, os.path.splitext(fig)[1])  # keeps GIFs animated
            i += skip
            continue
        md.append(line)
        i += 1

    text = "\n".join(md)
    text = text.replace(BS + "[", "[").replace(BS + "]", "]")
    text = re.sub(r"\n{3,}", "\n\n", text)
    note = ("<!-- Medium twin of ../README.md, generated by scripts/make_medium.py. Do not edit by hand. -->\n\n")
    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(note + text)

    # paste.html: one image slot per image, caption as an italic line under it
    body = markdown.markdown(text, extensions=["fenced_code"])

    def slot(m):
        name, alt = m.group(2), html.unescape(m.group(1))
        if image_base:  # Medium drops <figcaption> on paste, so the caption stays as the italic line below;
            # ?v=<content hash> makes Medium and GitHub's cache fetch a changed image anew
            v = hashlib.sha1(open(os.path.join(OUT, "images", name), "rb").read()).hexdigest()[:8]
            return f'<figure><img src="{image_base.rstrip("/")}/{name}?v={v}" alt="{html.escape(alt)}"></figure>'
        return (f'<p class="slot">[Upload image: images/{name}]</p>')

    body = re.sub(r'<p><img alt="([^"]*)" src="images/([^"]+)" ?/?></p>', slot, body)
    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Medium paste: BRIDGE</title>
<style>
body {{ max-width: 720px; margin: 40px auto; font-family: Georgia, serif; font-size: 19px; line-height: 1.6; color: #242424; }}
.slot {{ background: #fff6d6; border: 2px dashed #d9a400; padding: 14px; font-family: Consolas, monospace; font-size: 15px; }}
pre {{ background: #f3f3f1; padding: 12px; overflow-x: auto; font-size: 14px; }}
img {{ max-width: 100%; }}
.howto {{ font-family: sans-serif; font-size: 14px; background: #eef4fd; padding: 12px 16px; border-radius: 8px; }}
</style></head><body>
<!-- the box below is not part of the post: do not copy it -->
<div class="howto">Select from the title down, copy and paste into a new Medium story.
{"Images come from " + html.escape(image_base) + "; each caption is the italic line under its image." if image_base else
 "Then replace each yellow box with that file from blog/medium/images/ and move the italic line under it into the image caption."}
</div>
{body}
</body></html>"""
    with open(os.path.join(OUT, "paste.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print(f"wrote {OUT}: README.md, paste.html, {len(images)} images")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-base", default=None, help="public URL of blog/medium/images/ (optional)")
    convert(ap.parse_args().image_base)
