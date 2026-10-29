"""Publish a complete gate-geometry archive and build static layer galleries.

Copy numerical evidence and all 168 detailed figures byte-for-byte into a
repository destination. A portable HTML page per layer groups its six matrix/
family comparisons without shrinking the original figures. Optional contact
sheets support a coverage-oriented visual review; detailed figures remain the
primary readable artifacts.
"""

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from intervention_geometry import FAMILIES, PROJECTIONS, dump, reference


def publish(source, destination, contact_dir):
    source, destination, contact_dir = map(Path, (source, destination, contact_dir))
    summary = json.loads((source / "summary.json").read_text())
    records = [json.loads(line) for line in (source / "geometry.jsonl").read_text().splitlines()]
    audits = [json.loads(line) for line in (source / "plot-audit.jsonl").read_text().splitlines()]
    assert summary["comparisons"] == len(records) == len(audits) == 168
    assert summary["views"] == 336 and summary["input_hashes_before_after_equal"]
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "figures").mkdir()
    (destination / "layers").mkdir()
    contact_dir.mkdir(parents=True, exist_ok=False)
    copied = {}
    for name in (
        "geometry.jsonl",
        "depth.jsonl",
        "config.json",
        "coordinate-identity.json",
        "checkpoints.jsonl",
        "summary.json",
        "plot-audit.jsonl",
        "index.html",
        "figure-index.md",
    ):
        shutil.copyfile(source / name, destination / name)
        ref = reference(source / name)
        assert reference(destination / name)["sha256"] == ref["sha256"]
        copied[name] = ref
    for audit in audits:
        ref = audit["figure"]
        name = "figures/" + Path(ref["path"]).name
        assert reference(source / name) == ref
        shutil.copyfile(source / name, destination / name)
        assert reference(destination / name)["sha256"] == ref["sha256"]
        copied[name] = ref
    for layer in range(28):
        layer_records = [
            next(r for r in records if (r["family"], r["projection"], r["layer"]) == (f, p, layer))
            for f in FAMILIES
            for p in PROJECTIONS
        ]
        page = (
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            f"<title>Layer {layer:02d} intervention geometry</title>"
            "<style>body{font:16px system-ui;margin:2em}img{width:100%;max-width:1700px}"
            "figure{margin:1em 0 3em}</style>"
            '<a href="../index.html">Complete index</a>'
            f"<h1>Layer {layer:02d}: all three projections, both families</h1>"
            "<p>Each image is one fixed comparison, with raw and pattern PCA and exact distances. "
            "Click for the full resolution figure. Axes are local to each view.</p>"
        )
        sheet = Image.new("RGB", (1800, 1280), "white")
        draw = ImageDraw.Draw(sheet)
        for i, r in enumerate(layer_records):
            name = r["id"] + ".png"
            page += (
                f'<figure><figcaption>{r["id"]}</figcaption><a href="../figures/{name}">'
                f'<img loading="lazy" src="../figures/{name}" alt="{r["id"]}"></a></figure>'
            )
            with Image.open(source / "figures" / name) as image:
                thumb = image.convert("RGB")
                thumb.thumbnail((600, 612))
                x, y = (i % 3) * 600, (i // 3) * 640
                draw.text((x + 8, y + 4), r["id"], fill="black")
                sheet.paste(thumb, (x, y + 25))
        (destination / "layers" / f"layer{layer:02d}.html").write_text(page + "</html>")
        sheet.save(contact_dir / f"layer{layer:02d}.png")
    index = (destination / "index.html").read_text()
    for layer in range(28):
        index = index.replace(
            f"<th>{layer:02d}</th>",
            f'<th><a href="layers/layer{layer:02d}.html">{layer:02d}</a></th>',
        )
    (destination / "index.html").write_text(index)
    dump(
        destination / "publication.json",
        {
            "archive": str(source.resolve()),
            "files": copied,
            "geometry_source": reference(source / "sources" / "intervention_geometry.py"),
            "publication_source": reference(__file__),
            "copy_validation": "Every numerical file and detailed figure copied byte-for-byte by SHA256",
            "review_contact_sheets": str(contact_dir.resolve()),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--contact-dir", required=True)
    args = parser.parse_args()
    publish(args.source, args.destination, args.contact_dir)
