"""Render article figure references from the exact source PDFs, without source text or metadata."""
import argparse
import hashlib
import json
from pathlib import Path

import fitz
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def render(source_dir, out, check=False):
    inventory = json.loads((ROOT / 'reference/figure_source_inventory.json').read_text())
    if not check:
        out.mkdir(parents=True, exist_ok=True)
    for entry in inventory['figures']:
        src = source_dir / entry['source']
        if hashlib.sha256(src.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f"Source fingerprint mismatch: {entry['source']}")
        with fitz.open(src) as doc:
            if len(doc) != 1:
                raise ValueError('Expected a single-page figure')
            page = doc[0]
            rect = page.rect
            if entry['clip_top_pt']:
                # Remove the entire quoted source-comment region before rasterization.
                rect = fitz.Rect(rect.x0, entry['clip_top_pt'], rect.x1, rect.y1)
            pix = page.get_pixmap(matrix=fitz.Matrix(4, 4), clip=rect, alpha=False)
            image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
            target = out / entry['reference']
            if check:
                with Image.open(target) as existing:
                    if existing.mode != image.mode or existing.size != image.size or existing.tobytes() != image.tobytes():
                        raise ValueError(f'Reference pixels differ: {target.name}')
            else:
                image.save(target, format='PNG', optimize=True)
    print(f"PASS: {len(inventory['figures'])} source PDF fingerprints and rendered references verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_dir', type=Path, help='Directory containing the original figure PDFs')
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/figure_references')
    parser.add_argument('--check', action='store_true', help='Compare rendered pixels with existing reference PNGs')
    args = parser.parse_args()
    render(args.source_dir, args.out, args.check)


if __name__ == '__main__':
    main()
