# Fire Wings 3D-Printable Keychain

A flat-back keychain featuring the Fire Wings rooster/flame mark and wordmark.

## Model

| File | Description |
|------|-------------|
| `fire_wings_keychain.stl` | Printable mesh (mm units) |
| `fire_wings_keychain_preview.png` | Top-view layout preview |
| `fire_wings_keychain_layout.svg` | Vector layout (mm) |
| `fire_wings_keychain_3d.png` | Perspective preview |
| `assets/` | Source logo + extracted icon used to build the mesh |

## Specs

- **Size:** 50.8 × 38.1 mm (2.0 × 1.5 in)
- **Base thickness:** 1.6 mm
- **Raised features:** +1.2 mm (border, icon, text) — total height 2.8 mm
- **Corner radius:** 2.5 mm
- **Keyring hole:** Ø 4.0 mm, top-left corner
- **Orientation:** Print flat on the back; border/logo/text face up

## Suggested print settings (FDM)

- **Layer height:** 0.16–0.20 mm
- **Infill:** 15–20%
- **Walls:** 2–3
- **Supports:** None
- **Bed adhesion:** Brim optional
- **Multi-color (optional):** Pause/filament change at the first raised layer (~1.6 mm) to print the base in one color and the border/logo/text in another

## Regenerate

```bash
pip install -r requirements.txt
python scripts/generate_keychain.py
```

The generator traces the official rooster/flame mark from `assets/source_fire_wings_logo.png`, lays out a stacked icon + `FIRE WINGS` wordmark, and exports a watertight STL.
