# Gravitational Waves as Spatial Refraction

10 s / 960×540 / 24 fps

![Contact sheet](docs/contact-sheet.png)

## Problem

Media representations of gravitational waves usually employ glowing rings. This representation is inconsistent with the physics: gravitational waves are metric perturbations whose observable effect is the deflection of light and the deformation of the background field, not an emitting structure.

More than twenty earlier versions approximated the effect by drawing rings. The result had no relation to the mechanism and diverged further with each revision.

## Method

The wave is modelled as a **screen-space displacement field** applied to the background rather than composited over it:

```
background (nebula + three star layers)
    ↓ per-pixel resampling: static lens α = k·Rs²/b, plus an outgoing quadrupole wave packet
    ↓ thin disk, tidal stream, deformable black-hole shadow
image
```

| Parameter | Role |
|---|---|
| Displacement gradient | Determines compression and shear of the background |
| Wave packet envelope | Dual Gaussian (narrow front, broad wake) to avoid a distinct shell |
| Tangential component | Produces rotational distortion rather than radial compression |
| Quadrupole modulation | cos(2θ), corresponding to the quadrupole nature of the wave |

After resampling, stars located on the wavefront are stretched into short arcs. The effect follows directly from the displacement gradient and is not drawn separately.

## Results

- The wave emits nothing; orange appears only in the inner accretion disk, the star, and the merger flare
- The wavefront is made visible through deformation of the background nebula and star field
- The shadow radius is a function of θ and t and can deform (circle → ellipse → damped oscillation → recovery); the photon ring follows the deformed boundary

## Contents

| File | Content |
|---|---|
| `render_blackhole.py` | Single-file renderer, no external assets |
| `blackhole_gw_v6.mp4` | Current version (see Releases) |
| `docs/` | Frame comparisons and parameter notes |

## Files

| File | Content |
|---|---|
| `render_blackhole.py` | Single-file renderer, no external assets |
| `docs/parameters.md` | Parameters, field definition, timeline, measurements |
| `docs/contact-sheet.png` | 12-frame contact sheet |
| `docs/still-*.jpg` | Key frames |
| Releases | Film `blackhole_gw_v6.mp4` and contact sheet |

## Reproduction

```bash
pip install opencv-python numpy scipy
python render_blackhole.py --still 6.8     # single frame, ~1.5 s
python render_blackhole.py --video         # 240 frames, ~6 min
```

## Status

Migration in progress.
