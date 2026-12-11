"""Build a self-contained local reading copy from the Distill post and assets."""

import argparse
import html
import re
import subprocess
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
POST = ROOT / "_posts/2026-04-27-spectral-gates.md"
FIGURE = re.compile(r'{% include figure\.liquid path="([^"]+)" class="img-fluid" alt="([^"]+)" %}')
CITATION = re.compile(r'<d-cite key="([^"]+)"></d-cite>')
STYLES = """
<style>
html {background:#f9fbfc; color:#172e38}
body {background:white; max-width:46rem; margin:0 auto; padding:3rem 2rem 4rem;
      font:1.06rem/1.65 system-ui, sans-serif}
h1,h2,h3 {line-height:1.17; letter-spacing:-.025em; color:#142f3b}
h1 {font-size:clamp(2rem,5vw,3.25rem); margin-bottom:.6rem}
h2 {font-size:1.82rem; margin-top:2.4rem}
h3 {font-size:1.25rem; margin-top:1.8rem}
a {color:#075e77; text-underline-offset:.16em}
header .author {color:#435e6b; text-align:left}
.subtitle {font-size:1.18rem; line-height:1.55; color:#435e6b; text-align:left}
#TOC {border-top:1px solid #dadfe1; border-bottom:1px solid #dadfe1; padding:.55rem 0}
#TOC a {text-decoration:none}
#TOC ul {list-style:none; padding-left:1.1rem}
figure {margin:1.5rem 0 .15rem}
figure img {display:block; width:100%; height:auto}
.caption {color:#435e6b; font-size:.89rem; line-height:1.55; margin:0 0 1.75rem}
table {display:block; max-width:100%; overflow:auto; font-size:.89rem}
th {text-align:left}
@media(max-width:520px) {body {padding:1.6rem 1rem 3rem} h2 {font-size:1.52rem}}
</style>
"""


def asset(match):
    path, alt = match.groups()
    if not (ROOT / path).is_file():
        raise FileNotFoundError(path)
    return f'<figure><img src="{html.escape(path)}" alt="{html.escape(alt)}"></figure>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    delimiter, front, body = POST.read_text().split("---", 2)
    if delimiter:
        raise ValueError("Expected Distill front matter")
    meta = yaml.safe_load(front)
    if meta["layout"] != "distill":
        raise ValueError("Expected the Distill layout")
    body = re.sub(r"\$\$([^\n]+?)\$\$", r"$\1$", body)
    body = FIGURE.sub(asset, body)
    body = CITATION.sub(r"[@\1]", body)
    if any(marker in body for marker in ("{%", "<d-cite")):
        raise ValueError("Unexpected template directive in reading copy")
    metadata = {
        "title": meta["title"],
        "subtitle": meta["description"],
        "author": [
            f"{author['name']} · {author['affiliations']['name']}" for author in meta["authors"]
        ],
    }
    markdown = "---\n" + yaml.safe_dump(metadata, allow_unicode=True) + "---\n" + body
    with tempfile.TemporaryDirectory() as directory:
        header = Path(directory) / "styles.html"
        header.write_text(STYLES)
        subprocess.run(
            [
                "pandoc",
                "--from=markdown+tex_math_dollars+tex_math_double_backslash+raw_html",
                "--to=html5",
                "--standalone",
                "--embed-resources",
                "--math-method=mathml",
                "--toc",
                "--citeproc",
                "--bibliography",
                str(ROOT / "assets/bibliography" / meta["bibliography"]),
                "--include-in-header",
                str(header),
                "--output",
                str(output),
            ],
            cwd=ROOT,
            input=markdown,
            text=True,
            check=True,
        )
    print(output)


if __name__ == "__main__":
    main()
