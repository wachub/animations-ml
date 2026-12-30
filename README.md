# animations-ml

Animated 3D plots and ML explanation videos, built on matplotlib.

## Files

- `plot3d.py`: the `Plot3D` class. Static and animated 3D surfaces, curves, points, vector fields and planes, with clean styling, and export to PNG, PDF, SVG, MP4 or GIF.
- `init_animation.py`: an example video explaining why weight initialisation matters (naive, Xavier and He initialisation across a 30-layer network).

## Requirements

```
pip install -r requirements.txt
```

MP4 export needs `ffmpeg` on your PATH, or `pip install imageio-ffmpeg`. Without it, save to `.gif`.

## Quick start

```python
import numpy as np
from plot3d import Plot3D, orbit_camera

f = lambda x, y: np.sin(x) * np.cos(y)
p = Plot3D(title=lambda t: f"t = {t:.2f}", xlabel="x", ylabel="y", zlabel="z")
p.surface_fn(f, xlim=(-3, 3), ylim=(-3, 3), floor_contours=True)
p.save("figure.png")
p.save_video("out.mp4", frames=180, fps=30, camera=orbit_camera(360))
```

Animated elements take a time value `t` from 0 to 1. Use `grow_curve`, `moving_point`, `dynamic_surface`, `dynamic_plane` or `add_dynamic` for your own drawing.

## Run the example

```
python3 init_animation.py   # writes init_comparison.mp4 (about 5 minutes to render)
```

## Licence

Not yet chosen.
