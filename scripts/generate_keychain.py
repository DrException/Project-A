#!/usr/bin/env python3
"""Generate a 3D-printable Fire Wings logo keychain (STL + preview).

Uses the official Fire Wings rooster/flame mark extracted from brand artwork,
with a stacked layout (icon over wordmark) sized for a ~2" x 1.5" plate.

Design targets:
  - 50.8 mm x 38.1 mm rectangular plate (2.0 in x 1.5 in)
  - Flat-back print: thin base with raised perimeter, icon, and wordmark
  - Keychain hole near the top-left corner
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from PIL import Image
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.validation import make_valid
from skimage import measure

# ---------------------------------------------------------------------------
# Dimensions (mm)
# ---------------------------------------------------------------------------
WIDTH_MM = 50.8  # 2.0 in
HEIGHT_MM = 38.1  # 1.5 in
BASE_THICKNESS = 1.6
RAISE_HEIGHT = 1.2
BORDER_WIDTH = 1.8
CORNER_RADIUS = 2.5
HOLE_DIAMETER = 4.0
HOLE_INSET = 4.2  # center distance from outer edges
MARGIN = 2.2  # inner clearance from border for artwork

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "keychain"
ARTIFACT_DIR = Path("/opt/cursor/artifacts")
ASSETS_DIR = OUT_DIR / "assets"
SOURCE_LOGO = ASSETS_DIR / "source_fire_wings_logo.png"
FALLBACK_SOURCE_LOGO = Path("/tmp/logos/fw_white.png")
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/macos/Inter-Bold.ttf",
]


def rounded_rect(width: float, height: float, radius: float) -> Polygon:
    r = min(radius, width / 2.0, height / 2.0)
    if r <= 0:
        return box(0, 0, width, height)
    return unary_union(
        [
            Point(r, r).buffer(r),
            Point(width - r, r).buffer(r),
            Point(r, height - r).buffer(r),
            Point(width - r, height - r).buffer(r),
            box(r, 0, width - r, height),
            box(0, r, width, height - r),
        ]
    )


def choose_font() -> str:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return path
    raise FileNotFoundError("No suitable bold sans font found")


def mask_to_polygons(mask: np.ndarray, simplify: float = 0.4) -> Polygon:
    """Trace a binary mask (row 0 = top) into shapely polygons in y-up coords."""
    h, w = mask.shape
    # pad so contours close cleanly at edges
    padded = np.pad(mask.astype(float), 1, mode="constant")
    contours = measure.find_contours(padded, 0.5)
    polys = []
    for contour in contours:
        # undo padding; convert image (row, col) -> (x, y_up)
        cols = contour[:, 1] - 1
        rows = contour[:, 0] - 1
        xs = cols
        ys = (h - 1) - rows
        if len(xs) < 4:
            continue
        ring = LineString(np.column_stack([xs, ys]))
        if not ring.is_ring:
            coords = list(ring.coords)
            if coords[0] != coords[-1]:
                coords.append(coords[0])
            ring = LineString(coords)
        try:
            p = Polygon(ring)
        except Exception:
            continue
        if not p.is_valid:
            p = make_valid(p).buffer(0)
        if p.is_empty or p.area < 4:
            continue
        polys.append(p)

    if not polys:
        raise RuntimeError("No contours found in logo mask")

    polys = sorted(polys, key=lambda p: p.area, reverse=True)
    result = polys[0]
    for p in polys[1:]:
        # holes and nested cutouts
        if result.contains(p.representative_point()):
            result = result.difference(p)
        elif p.intersects(result):
            # prefer difference for overlapping inner loops
            inter = result.intersection(p)
            if inter.area > 0.6 * min(result.area, p.area):
                # largely overlapping duplicate — skip
                continue
            if result.contains(p.centroid):
                result = result.difference(p)
            else:
                result = unary_union([result, p])
        else:
            result = unary_union([result, p])

    result = make_valid(result).buffer(0)
    if simplify:
        result = result.simplify(simplify, preserve_topology=True)
    return make_valid(result).buffer(0)


def extract_official_icon(logo_path: Path) -> tuple[Polygon, Image.Image]:
    """Pull the center rooster/flame mark from the horizontal Fire Wings wordmark."""
    im = Image.open(logo_path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[..., 3]
    luma = arr[..., :3].astype(np.float32).mean(axis=2)
    mask = (alpha > 128) & (luma > 128)

    density = mask.sum(axis=0).astype(float)
    # smooth and find letter/icon runs
    kernel = np.ones(7) / 7.0
    smooth = np.convolve(density, kernel, mode="same")
    active = smooth > 8
    segments: list[tuple[int, int]] = []
    start = None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segments.append((start, i - 1))
            start = None
    if start is not None:
        segments.append((start, len(active) - 1))

    if not segments:
        raise RuntimeError("Could not segment logo columns")

    # Icon is the widest / heaviest central segment
    icon_seg = max(segments, key=lambda ab: (ab[1] - ab[0], density[ab[0] : ab[1] + 1].sum()))
    a, b = icon_seg
    band = mask[:, a : b + 1]
    ys = np.where(band.any(axis=1))[0]
    xs = np.where(band.any(axis=0))[0]
    x0, x1 = a + int(xs.min()), a + int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    icon_mask = mask[y0:y1, x0:x1]

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    preview = np.full((icon_mask.shape[0], icon_mask.shape[1], 3), 255, dtype=np.uint8)
    preview[icon_mask] = [227, 6, 19]
    icon_img = Image.fromarray(preview)
    icon_img.save(ASSETS_DIR / "fire_wings_icon.png")
    Image.fromarray((icon_mask.astype(np.uint8) * 255)).save(ASSETS_DIR / "fire_wings_icon_mask.png")

    # simplify in pixel space then scale later in mm
    poly = mask_to_polygons(icon_mask, simplify=0.8)
    return poly, icon_img


def text_polygon(text: str, font_path: str, size: float) -> Polygon:
    fp = FontProperties(fname=font_path, size=size)
    tp = TextPath((0, 0), text, prop=fp, size=size)
    rings = tp.to_polygons()
    shapes = []
    for ring in rings:
        if len(ring) < 3:
            continue
        p = Polygon([(float(x), float(y)) for x, y in ring])
        if not p.is_valid:
            p = make_valid(p).buffer(0)
        if p.is_empty or p.area < 1e-6:
            continue
        shapes.append(p)

    if not shapes:
        raise RuntimeError("Failed to outline text glyphs")

    shapes = sorted(shapes, key=lambda s: s.area, reverse=True)
    result = shapes[0]
    for s in shapes[1:]:
        if result.contains(s.representative_point()):
            result = result.difference(s)
        else:
            result = unary_union([result, s])
    # Slight thickening for FDM printability of thin glyph strokes
    return make_valid(result.buffer(0.10, join_style=2)).buffer(0)


def fit_polygon(poly: Polygon, target_w: float, target_h: float) -> Polygon:
    minx, miny, maxx, maxy = poly.bounds
    bw, bh = maxx - minx, maxy - miny
    scale = min(target_w / bw, target_h / bh)
    poly = affinity.scale(poly, scale, scale, origin=(0, 0))
    minx, miny, maxx, maxy = poly.bounds
    poly = affinity.translate(poly, -minx, -miny)
    return poly


def layout_artwork(icon_px: Polygon) -> Polygon:
    """Place icon (upper ~60%) and FIRE WINGS wordmark (lower band)."""
    inner_w = WIDTH_MM - 2 * (BORDER_WIDTH + MARGIN)
    inner_h = HEIGHT_MM - 2 * (BORDER_WIDTH + MARGIN)
    origin_x = BORDER_WIDTH + MARGIN
    origin_y = BORDER_WIDTH + MARGIN

    icon = fit_polygon(icon_px, inner_w * 0.55, inner_h * 0.58)
    iw, ih = icon.bounds[2], icon.bounds[3]
    icon_x = origin_x + (inner_w - iw) / 2
    # Upper portion (y-up): near top of inner area
    icon_y = origin_y + inner_h - ih - inner_h * 0.02
    icon = affinity.translate(icon, icon_x, icon_y)

    font = choose_font()
    word = text_polygon("FIRE WINGS", font, size=5.4)
    word = fit_polygon(word, inner_w * 0.92, inner_h * 0.22)
    tw, th = word.bounds[2], word.bounds[3]
    text_x = origin_x + (inner_w - tw) / 2
    text_y = origin_y + inner_h * 0.04
    # Keep a little gap under the icon
    max_text_top = icon_y - 1.2
    if text_y + th > max_text_top:
        overflow = (text_y + th) - max_text_top
        text_y = max(origin_y, text_y - overflow)
    word = affinity.translate(word, text_x, text_y)

    return make_valid(unary_union([icon, word])).buffer(0)


def extrude_polygon(poly: Polygon, height: float, z0: float = 0.0) -> trimesh.Trimesh:
    if poly.is_empty:
        return trimesh.Trimesh()
    if poly.geom_type == "MultiPolygon":
        meshes = [
            extrude_polygon(p, height, z0)
            for p in poly.geoms
            if (not p.is_empty) and p.area > 1e-4
        ]
        meshes = [m for m in meshes if len(m.faces)]
        return trimesh.util.concatenate(meshes) if meshes else trimesh.Trimesh()
    if poly.geom_type != "Polygon":
        poly = make_valid(poly).buffer(0)
        return extrude_polygon(poly, height, z0)

    mesh = trimesh.creation.extrude_polygon(poly, height=height)
    if z0:
        mesh.apply_translation([0, 0, z0])
    return mesh


def render_preview(art: Polygon, border: Polygon, plate: Polygon, hole, out_path: Path):
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=160)
    ax.set_aspect("equal")
    ax.set_facecolor("#f4f4f4")

    def add_poly(p, facecolor, edgecolor="#222", lw=0.6, alpha=1.0, z=1):
        geoms = p.geoms if p.geom_type == "MultiPolygon" else [p]
        for g in geoms:
            x, y = g.exterior.xy
            ax.fill(x, y, facecolor=facecolor, edgecolor=edgecolor, lw=lw, alpha=alpha, zorder=z)
            for interior in g.interiors:
                ix, iy = interior.xy
                ax.fill(ix, iy, facecolor="#f4f4f4", edgecolor=edgecolor, lw=0.4, zorder=z + 0.1)

    add_poly(plate, "#dddddd", z=1)
    add_poly(border, "#333333", z=2)
    add_poly(art, "#E30613", edgecolor="#9a0000", z=3)
    hx, hy = hole.exterior.xy
    ax.fill(hx, hy, facecolor="#f4f4f4", edgecolor="#333", lw=0.8, zorder=4)

    ax.set_xlim(-2, WIDTH_MM + 2)
    ax.set_ylim(-2, HEIGHT_MM + 2)
    ax.axis("off")
    ax.set_title("Fire Wings Keychain — top view (mm)", fontsize=11, pad=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_svg_preview(art: Polygon, border: Polygon, plate: Polygon, hole, out_path: Path):
    def poly_to_path(p: Polygon) -> str:
        parts = []
        geoms = p.geoms if p.geom_type == "MultiPolygon" else [p]
        for g in geoms:
            x, y = g.exterior.xy
            cmds = [f"M {x[0]:.3f},{HEIGHT_MM - y[0]:.3f}"]
            for xi, yi in zip(x[1:], y[1:]):
                cmds.append(f"L {xi:.3f},{HEIGHT_MM - yi:.3f}")
            cmds.append("Z")
            for interior in g.interiors:
                ix, iy = interior.xy
                cmds.append(f"M {ix[0]:.3f},{HEIGHT_MM - iy[0]:.3f}")
                for xi, yi in zip(ix[1:], iy[1:]):
                    cmds.append(f"L {xi:.3f},{HEIGHT_MM - yi:.3f}")
                cmds.append("Z")
            parts.append(" ".join(cmds))
        return " ".join(parts)

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH_MM} {HEIGHT_MM}" width="{WIDTH_MM}mm" height="{HEIGHT_MM}mm">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <path d="{poly_to_path(plate)}" fill="#e8e8e8" stroke="#222" stroke-width="0.15"/>
  <path d="{poly_to_path(border)}" fill="#222222"/>
  <path d="{poly_to_path(art)}" fill="#E30613"/>
  <path d="{poly_to_path(hole)}" fill="#ffffff" stroke="#222" stroke-width="0.15"/>
</svg>
'''
    out_path.write_text(svg)


def build_geometry():
    logo_path = SOURCE_LOGO if SOURCE_LOGO.exists() else FALLBACK_SOURCE_LOGO
    if not logo_path.exists():
        raise FileNotFoundError(
            f"Source logo missing at {SOURCE_LOGO}. Re-download Fire Wings artwork first."
        )

    icon_px, _ = extract_official_icon(logo_path)
    plate = rounded_rect(WIDTH_MM, HEIGHT_MM, CORNER_RADIUS)
    inner = rounded_rect(
        WIDTH_MM - 2 * BORDER_WIDTH,
        HEIGHT_MM - 2 * BORDER_WIDTH,
        max(0.5, CORNER_RADIUS - BORDER_WIDTH * 0.6),
    )
    inner = affinity.translate(inner, BORDER_WIDTH, BORDER_WIDTH)
    border = make_valid(plate.difference(inner)).buffer(0)

    art = layout_artwork(icon_px)
    art = make_valid(art.intersection(inner.buffer(-0.15))).buffer(0)

    hole = Point(HOLE_INSET, HEIGHT_MM - HOLE_INSET).buffer(HOLE_DIAMETER / 2, resolution=32)
    hole_pad = hole.buffer(1.1)
    art = make_valid(art.difference(hole_pad)).buffer(0)

    raised = make_valid(unary_union([border, art]).difference(hole)).buffer(0)
    base = make_valid(plate.difference(hole)).buffer(0)
    return plate, border, art, hole, base, raised


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    plate, border, art, hole, base, raised = build_geometry()

    model = trimesh.util.concatenate(
        [
            extrude_polygon(base, BASE_THICKNESS, 0.0),
            extrude_polygon(raised, RAISE_HEIGHT, BASE_THICKNESS),
        ]
    )
    trimesh.repair.fix_normals(model)

    stl_path = OUT_DIR / "fire_wings_keychain.stl"
    model.export(stl_path)

    preview_png = OUT_DIR / "fire_wings_keychain_preview.png"
    preview_svg = OUT_DIR / "fire_wings_keychain_layout.svg"
    render_preview(art, border, plate, hole, preview_png)
    write_svg_preview(art, border, plate, hole, preview_svg)

    for src in (stl_path, preview_png, preview_svg):
        dst = ARTIFACT_DIR / src.name
        dst.write_bytes(src.read_bytes())

    extents = model.extents
    print(f"Wrote {stl_path}")
    print(f"Mesh faces={len(model.faces)} vertices={len(model.vertices)}")
    print(f"Extents mm: {extents[0]:.2f} x {extents[1]:.2f} x {extents[2]:.2f}")
    print(f"Watertight: {model.is_watertight}")
    print(f"Preview: {preview_png}")


if __name__ == "__main__":
    main()
