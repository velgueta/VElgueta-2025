#!/usr/bin/env python3
"""Assemble the unchanged S6 panel PDFs into a single vector PDF.

Run Fig5_S6_amplitudes_from_csv.ipynb first. This script changes only page layout
and panel lettering; it never reads or transforms scientific measurements.
"""
import argparse
from pathlib import Path

import pymupdf


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, default=root / "figures")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    names = ["S6ab_amplitude_distance.pdf", "S6c_amplitude_slope.pdf", "S6d_amplitude_lithology.pdf"]
    sources = [pymupdf.open(args.figures / name) for name in names]
    if any(len(source) != 1 for source in sources):
        raise ValueError("Each panel input must have exactly one page")
    ratios = [source[0].rect.width / source[0].rect.height for source in sources]
    margin, gap, height = 20.0, 20.0, 576.0
    left_width = height * ratios[0]
    right_width = (height - gap) / (1 / ratios[1] + 1 / ratios[2])
    top_height = right_width / ratios[1]
    xright = margin + left_width + gap
    result = pymupdf.open()
    page = result.new_page(width=xright + right_width + margin, height=height + 2 * margin)
    regions = [pymupdf.Rect(margin, margin, margin + left_width, margin + height),
               pymupdf.Rect(xright, margin, xright + right_width, margin + top_height),
               pymupdf.Rect(xright, margin + top_height + gap, xright + right_width, margin + height)]
    for source, region in zip(sources, regions):
        page.show_pdf_page(region, source, 0)
    for label, x, y in [("a)", 4, margin + 15), ("b)", 4, margin + height / 2 + 15),
                        ("c)", xright - 17, margin + 15), ("d)", xright - 17, margin + top_height + gap + 15)]:
        page.insert_text((x, y), label, fontsize=16, fontname="hebo")
    output = args.output or args.figures / "Figure_S6_amplitudes.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output, garbage=4, deflate=True)
    print(output)
    for source in sources:
        source.close()
    result.close()


if __name__ == "__main__":
    main()
