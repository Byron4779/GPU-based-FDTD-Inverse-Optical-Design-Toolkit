"""Extract 40 x 40 binary Ag patterns from the supplied OE paper.

Only the geometry pixels are used. The paper's diffusion model is not imported
or reproduced. Each source bitmap is sampled at 40 cell centers, producing an
exact ``{0,1}`` array without grayscale interpolation.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


FIGURE_METADATA = {
    "fig8b_bars": {
        "page": 11,
        "figure": "Fig. 8(b)",
        "polarity": "white metal on black",
        "crop": [3059, 401, 3553, 895],
    },
    "fig10a_double_peak": {
        "page": 14,
        "figure": "Fig. 10(a)",
        "polarity": "black metal on white",
        "crop": [1141, 282, 2357, 1498],
    },
    "fig11a_double_peak": {
        "page": 14,
        "figure": "Fig. 11(a)",
        "polarity": "black metal on white",
        "crop": [935, 147, 2224, 1436],
    },
}


def _largest_figure_image(page):
    candidates = []
    for xref, *_rest in page.get_images(full=True):
        info = page.parent.extract_image(xref)
        area = int(info["width"]) * int(info["height"])
        candidates.append((area, int(xref), info["image"]))
    if not candidates:
        raise ValueError(f"page {page.number + 1} contains no raster figure.")
    area, xref, image = max(candidates)
    return area, xref, Image.open(io.BytesIO(image)).convert("L")


def _figure_images(document):
    fig8_area, fig8_xref, fig8 = _largest_figure_image(document[10])
    page14 = []
    for xref, *_rest in document[13].get_images(full=True):
        info = document.extract_image(xref)
        area = int(info["width"]) * int(info["height"])
        if area > 1_000_000:
            page14.append(
                (area, int(xref), Image.open(io.BytesIO(info["image"])).convert("L"))
            )
    page14.sort(key=lambda item: item[1])
    if len(page14) != 2:
        raise ValueError("expected the two Fig. 10/11 rasters on page 14.")
    return {
        "fig8": (fig8_area, fig8_xref, fig8),
        "fig10": page14[0],
        "fig11": page14[1],
    }


def _sample_cell(image, crop, white_is_metal):
    x0, y0, x1, y1 = (int(value) for value in crop)
    if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
        raise ValueError(f"crop {crop} lies outside image {image.size}.")
    pixels = np.asarray(image)
    x = x0 + (np.arange(40) + 0.5) * (x1 - x0) / 40.0
    y = y0 + (np.arange(40) + 0.5) * (y1 - y0) / 40.0
    sampled = pixels[
        np.floor(y).astype(int)[:, None],
        np.floor(x).astype(int)[None, :],
    ]
    density_xy_from_top = (
        sampled > 127 if white_is_metal else sampled < 128
    ).astype(np.uint8)
    # Public rho[x, y] uses positive y upward.
    return np.flipud(density_xy_from_top).T


def _detect_fig10_cell(image):
    crop_x0, crop_y0, crop_x1, crop_y1 = 900, 250, 2500, 2100
    region = np.asarray(image.crop((crop_x0, crop_y0, crop_x1, crop_y1)))
    labels, count = ndimage.label(region < 64)
    objects = ndimage.find_objects(labels)
    boxes = []
    for label, box in enumerate(objects, start=1):
        if box is None:
            continue
        area = int(np.count_nonzero(labels[box] == label))
        y0, y1 = box[0].start, box[0].stop
        x0, x1 = box[1].start, box[1].stop
        if area > 10_000 and y0 < 1400:
            boxes.append((x0, y0, x1, y1, area))
    if not boxes:
        raise ValueError("Fig. 10 pattern components were not found.")
    left = min(box[0] for box in boxes)
    right = max(box[2] for box in boxes)
    top = min(box[1] for box in boxes)
    side = right - left
    return [crop_x0 + left, crop_y0 + top, crop_x0 + right, crop_y0 + top + side]


def _detect_fig11_cell(image):
    crop_x0, crop_y0, crop_x1, crop_y1 = 900, 80, 2400, 1650
    region = np.asarray(image.crop((crop_x0, crop_y0, crop_x1, crop_y1)))
    labels, count = ndimage.label(region < 64)
    areas = ndimage.sum(region < 64, labels, range(1, count + 1))
    if not len(areas):
        raise ValueError("Fig. 11 pattern was not found.")
    label = int(np.argmax(areas)) + 1
    box = ndimage.find_objects(labels)[label - 1]
    y0, y1 = box[0].start, box[0].stop
    x0, x1 = box[1].start, box[1].stop
    side = x1 - x0
    center_y = 0.5 * (y0 + y1)
    cell_y0 = int(round(center_y - side / 2))
    return [
        crop_x0 + x0,
        crop_y0 + cell_y0,
        crop_x0 + x0 + side,
        crop_y0 + cell_y0 + side,
    ]


def extract_patterns(pdf_path, output_path):
    import pymupdf

    document = pymupdf.open(pdf_path)
    images = _figure_images(document)
    crops = {
        "fig8b_bars": FIGURE_METADATA["fig8b_bars"]["crop"],
        "fig10a_double_peak": _detect_fig10_cell(images["fig10"][2]),
        "fig11a_double_peak": _detect_fig11_cell(images["fig11"][2]),
    }
    patterns = {}
    metadata = {}
    for name, crop in crops.items():
        image_key = "fig8" if name.startswith("fig8") else (
            "fig10" if name.startswith("fig10") else "fig11"
        )
        density = _sample_cell(
            images[image_key][2],
            crop,
            white_is_metal=name == "fig8b_bars",
        )
        if density.shape != (40, 40):
            raise AssertionError(f"{name} did not produce a 40 x 40 array.")
        if not np.all((density == 0) | (density == 1)):
            raise AssertionError(f"{name} is not binary.")
        patterns[name] = density
        entry = dict(FIGURE_METADATA[name])
        entry["crop"] = [int(value) for value in crop]
        entry["cell_side_pixels"] = int(crop[2] - crop[0])
        entry["array"] = [int(value) for value in density.shape]
        entry["fill_fraction"] = float(density.mean())
        entry["sampling"] = "40 nearest cell-center samples in each axis"
        metadata[name] = entry

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        **patterns,
        metadata=np.asarray(json.dumps(metadata, indent=2)),
    )
    return patterns, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument(
        "--output",
        default="examples/planar_ag_mim_patterns_40x40.npz",
    )
    args = parser.parse_args()
    patterns, metadata = extract_patterns(args.pdf, args.output)
    for name, density in patterns.items():
        print(
            f"{name}: fill={density.mean():.4f}, "
            f"figure={metadata[name]['figure']}"
        )
    print("Created:", args.output)


if __name__ == "__main__":
    main()
