"""
plot3d.py

General-purpose 3D plotting with clean styling, animation and video export.
Built on matplotlib, so the same scene can be shown, saved as an image, or
rendered to MP4 / GIF with no extra services.

Static scene
------------
    import numpy as np
    from plot3d import Plot3D

    p = Plot3D(title="Ripples", xlabel="x", ylabel="y", zlabel="z")
    p.surface_fn(lambda x, y: np.sin(x) * np.cos(y), xlim=(-3, 3), ylim=(-3, 3),
                 floor_contours=True)
    p.curve(path_xyz, label="path")
    p.points([[0, 0, 0]], labels=["origin"])
    p.show()          # or p.save("figure.png")

Animation
---------
Every animated element is a function of t in [0, 1]:

    p = Plot3D(title=lambda t: f"t = {t:.2f}")       # titles can animate too
    p.surface_fn(f, xlim=(-3, 3), ylim=(-3, 3))
    p.grow_curve(path_xyz, label="trail")            # draws up to fraction t
    p.moving_point(path_xyz, label="ball")           # marker at fraction t
    p.add_dynamic(lambda ax, t: ax.plot(...))        # anything else, you draw it
    p.save_video("out.mp4", frames=180, fps=30, camera=orbit_camera(360))

Requirements: numpy, matplotlib. MP4 needs ffmpeg on PATH, or the
`imageio-ffmpeg` package. Without ffmpeg, a .gif path still works (Pillow).
"""

from __future__ import annotations

import shutil

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize

# ------------------------------------------------------------------ palette
INK = "#1f2328"        # titles, labels
MUTED = "#6e7781"      # ticks, axis lines
GRID = "#d8dee4"       # grid lines
PANE = "#f6f8fa"       # wall fill
BACKGROUND = "white"

# Restrained blue -> teal -> sand ramp for surfaces.
DEFAULT_CMAP = LinearSegmentedColormap.from_list(
    "plot3d_default", ["#17294d", "#2c5d8f", "#4a9aae", "#9fd3c2", "#f3efdc"]
)
# Accent colours for curves and points, in order of use.
ACCENTS = ["#d1495b", "#2a9d8f", "#e9a03b", "#6a4c93", "#1d70b8", "#333333"]
_ZTOP = 50   # zorder that keeps curves and markers drawn over surfaces


# ----------------------------------------------------------------- helpers
def orbit_camera(degrees: float = 360.0, elev: float | None = None,
                 start_azim: float | None = None):
    """Camera path for save_video: the view turns `degrees` over the animation."""
    def camera(t: float, base_elev: float, base_azim: float):
        a0 = base_azim if start_azim is None else start_azim
        return (base_elev if elev is None else elev, a0 + degrees * t)
    return camera


def plane_mesh(point, normal, half_size: float = 1.0, n: int = 20):
    """Grid (X, Y, Z) of a square plane centred on `point` with the given `normal`."""
    p = np.asarray(point, float)
    nrm = np.asarray(normal, float)
    nrm = nrm / np.linalg.norm(nrm)
    helper = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(nrm, helper)
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    s = np.linspace(-half_size, half_size, n)
    S, T = np.meshgrid(s, s)
    P = p + S[..., None] * u + T[..., None] * v
    return P[..., 0], P[..., 1], P[..., 2]


def _marker(ax, P, color, size, order, label=None):
    """Markers drawn as 2D-style lines, because matplotlib ignores zorder for 3D scatter."""
    ax.plot(P[:, 0], P[:, 1], P[:, 2], linestyle="none", marker="o",
            markersize=np.sqrt(size), color=color, markeredgecolor="white",
            markeredgewidth=0.9, zorder=order, label=label)


def _draw_surface(ax, X, Y, Z, C, cmap, alpha, shade, wire, vrange=None):
    """Shaded, coloured surface. C sets the colour, Z the geometry.
    vrange: fixed (vmin, vmax) for colours, so colours mean the same in every frame."""
    if vrange is None:
        norm = Normalize(vmin=np.nanmin(C), vmax=np.nanmax(C))
    else:
        norm = Normalize(vmin=vrange[0], vmax=vrange[1])
    if shade:
        dx = float(X[0, 1] - X[0, 0]) or 1.0
        dy = float(Y[1, 0] - Y[0, 0]) or 1.0
        rgb = LightSource(azdeg=315, altdeg=35).shade(
            C, cmap=cmap, norm=norm, blend_mode="soft", dx=dx, dy=dy)[..., :3]
    else:
        rgb = cmap(norm(C))[..., :3]
    rgba = np.dstack([rgb, np.full(Z.shape, alpha)])
    ax.plot_surface(X, Y, Z, facecolors=rgba, rstride=1, cstride=1,
                    linewidth=0, antialiased=True, shade=False)
    if wire:
        step = max(1, X.shape[0] // 12)
        ax.plot_wireframe(X, Y, Z, rstride=step, cstride=step,
                          color=INK, linewidth=0.35, alpha=0.35)


# ------------------------------------------------------------------- class
class Plot3D:
    """A labelled, cleanly styled 3D scene that can be shown, saved or animated."""

    def __init__(self, *, title=None, xlabel: str = "x", ylabel: str = "y",
                 zlabel: str = "z", xlim=None, ylim=None, zlim=None,
                 figsize=(8, 7), dpi: int = 100, elev: float = 24,
                 azim: float = -58, box_aspect=(1.0, 1.0, 0.8),
                 cmap=DEFAULT_CMAP, font_size: int = 10):
        """
        title: str, or a function t -> str for animated titles.
        xlim / ylim / zlim: (lo, hi). Default: fitted to the static data.
        box_aspect: relative length of the x, y and z axes on screen.
        """
        self.title = title
        self.labels = (xlabel, ylabel, zlabel)
        self._user_lims = (xlim, ylim, zlim)
        self.figsize = figsize
        self.dpi = dpi
        self.elev, self.azim = elev, azim
        self.box_aspect = box_aspect
        self.cmap = cmap
        self.font_size = font_size

        self._static: list = []      # layers drawn once per frame: fn(ax, t)
        self._dynamic: list = []     # layers that depend on t: fn(ax, t)
        self._extents: list = []     # point clouds used to fit the default limits
        self._zlo = 0.0              # floor height, used by floor contours
        self.fig = None
        self.ax = None

    # ------------------------------------------------------- static layers
    def surface(self, X, Y, Z, *, color_by=None, cmap=None, alpha: float = 1.0,
                shade: bool = True, wire: bool = False, floor_contours: bool = False,
                n_contours: int = 12):
        """
        A surface from grids X, Y, Z (as from np.meshgrid).
        color_by: optional grid of values that sets colours (default: Z).
        floor_contours: project level curves of Z onto the floor of the plot.
        """
        X, Y, Z = (np.asarray(a, float) for a in (X, Y, Z))
        C = Z if color_by is None else np.asarray(color_by, float)
        cmap = self.cmap if cmap is None else cmap
        cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
        self._extents.append(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])[::7])

        def layer(ax, t):
            _draw_surface(ax, X, Y, Z, C, cmap, alpha, shade, wire)
            if floor_contours:
                ax.contour(X, Y, Z, levels=n_contours, zdir="z", offset=self._zlo,
                           cmap=cmap, linewidths=0.7, alpha=0.9)
        self._static.append(layer)
        return self

    def surface_fn(self, f, xlim=(-3, 3), ylim=(-3, 3), n: int = 90, **kwargs):
        """Surface z = f(x, y) over a rectangle. Extra keyword arguments go to surface()."""
        x = np.linspace(*xlim, n)
        y = np.linspace(*ylim, n)
        X, Y = np.meshgrid(x, y)
        return self.surface(X, Y, np.asarray(f(X, Y), float), **kwargs)

    def curve(self, P, *, color: str = ACCENTS[0], lw: float = 2.4, label=None,
              on_top: bool = True):
        """
        A static polyline through the (N, 3) points P.
        on_top: draw over the surfaces. matplotlib sorts 3D artists by depth,
        so a curve that lies behind a surface is otherwise hidden in patches.
        """
        P = np.asarray(P, float)
        self._extents.append(P)
        order = _ZTOP if on_top else 2

        def layer(ax, t):
            ax.plot(P[:, 0], P[:, 1], P[:, 2], color=color, lw=lw, zorder=order,
                    solid_capstyle="round", label=label)
        self._static.append(layer)
        return self

    def points(self, P, *, color: str = ACCENTS[0], size: float = 45,
               labels=None, label=None, on_top: bool = True):
        """Static markers at the (N, 3) points P, optionally with text labels."""
        P = np.asarray(P, float)
        self._extents.append(P)
        order = _ZTOP if on_top else 2

        def layer(ax, t):
            _marker(ax, P, color, size, order, label)
            if labels is not None:
                for (x, y, z), text in zip(P, labels):
                    ax.text(x, y, z, f"  {text}", color=INK, fontsize=self.font_size,
                            zorder=order)
        self._static.append(layer)
        return self

    def vectors(self, origins, vecs, *, color: str = INK, lw: float = 1.0,
                length: float = 1.0, label=None):
        """Arrows from `origins` along `vecs` (both (N, 3))."""
        O = np.asarray(origins, float)
        V = np.asarray(vecs, float)
        self._extents.extend([O, O + V])

        def layer(ax, t):
            ax.quiver(O[:, 0], O[:, 1], O[:, 2], V[:, 0], V[:, 1], V[:, 2],
                      length=length, normalize=False, color=color, linewidth=lw,
                      arrow_length_ratio=0.25, label=label)
        self._static.append(layer)
        return self

    def plane(self, point, normal, *, half_size: float = 1.0, color: str = ACCENTS[1],
              alpha: float = 0.45, n: int = 20):
        """A square plane through `point` with the given `normal`."""
        X, Y, Z = plane_mesh(point, normal, half_size, n)
        self._extents.append(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]))

        def layer(ax, t):
            ax.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0,
                            antialiased=True, shade=True)
        self._static.append(layer)
        return self

    # --------------------------------------------------- animated layers
    def add_dynamic(self, fn):
        """Add a layer fn(ax, t) that is redrawn every frame, t in [0, 1]."""
        self._dynamic.append(fn)
        return self

    def grow_curve(self, P, *, color: str = ACCENTS[0], lw: float = 2.4, label=None):
        """A curve that is drawn progressively: the first fraction t of P."""
        P = np.asarray(P, float)
        self._extents.append(P)

        def layer(ax, t):
            k = max(2, int(round(t * (len(P) - 1))) + 1)
            ax.plot(P[:k, 0], P[:k, 1], P[:k, 2], color=color, lw=lw, zorder=_ZTOP,
                    solid_capstyle="round", label=label)
        self._dynamic.append(layer)
        return self

    def moving_point(self, P, *, color: str = ACCENTS[0], size: float = 90,
                     label=None):
        """A marker that travels along P as t goes from 0 to 1."""
        P = np.asarray(P, float)
        self._extents.append(P)

        def layer(ax, t):
            i = int(round(t * (len(P) - 1)))
            _marker(ax, P[i:i + 1], color, size, _ZTOP, label)
        self._dynamic.append(layer)
        return self

    def dynamic_surface(self, fn, *, cmap=None, alpha: float = 1.0, vrange=None):
        """A surface that changes over time: fn(t) returns grids (X, Y, Z).
        vrange: optional fixed (vmin, vmax) for the colour scale."""
        cmap = self.cmap if cmap is None else cmap
        cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap

        def layer(ax, t):
            X, Y, Z = fn(t)
            _draw_surface(ax, np.asarray(X, float), np.asarray(Y, float),
                          np.asarray(Z, float), np.asarray(Z, float),
                          cmap, alpha, True, False, vrange=vrange)
        self._dynamic.append(layer)
        return self

    def dynamic_plane(self, point_fn, normal_fn, *, half_size: float = 1.0,
                      color: str = ACCENTS[1], alpha: float = 0.45):
        """A plane whose point and normal change over time: point_fn(t), normal_fn(t)."""
        def layer(ax, t):
            X, Y, Z = plane_mesh(point_fn(t), normal_fn(t), half_size)
            ax.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0,
                            antialiased=True, shade=True)
        self._dynamic.append(layer)
        return self

    # ------------------------------------------------------------ drawing
    def _bounds(self):
        """(lo, hi) arrays for x, y, z: user limits where given, else fitted to the data."""
        if self._extents:
            allp = np.vstack(self._extents)
            lo, hi = allp.min(axis=0), allp.max(axis=0)
        else:
            lo, hi = np.full(3, -1.0), np.full(3, 1.0)
        pad = 0.04 * np.where(hi - lo > 0, hi - lo, 1.0)
        lo, hi = lo - pad, hi + pad
        out = []
        for i, user in enumerate(self._user_lims):
            out.append(tuple(user) if user is not None else (lo[i], hi[i]))
        return out

    def _style(self, ax, t: float, elev, azim):
        xlim, ylim, zlim = self._bounds()
        self._zlo = zlim[0]
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(*zlim)
        ax.set_box_aspect(self.box_aspect)
        ax.view_init(elev=elev, azim=azim)

        labelpad = 8
        for axis, text in zip((ax.xaxis, ax.yaxis, ax.zaxis), self.labels):
            axis.set_pane_color(mpl.colors.to_rgba(PANE))
            axis.line.set_color(MUTED)
            axis.label.set_color(INK)
            axis.label.set_fontsize(self.font_size + 1)
            axis.labelpad = labelpad
            axis.set_label_text(text)
        ax.tick_params(colors=MUTED, labelsize=self.font_size - 1, pad=2,
                       grid_color=GRID, grid_linewidth=0.6)
        ax.grid(True)

        title = self.title(t) if callable(self.title) else self.title
        if title:
            ax.set_title(title, color=INK, fontsize=self.font_size + 5, pad=6)

    def render(self, t: float = 0.0, *, elev=None, azim=None):
        """Draw the whole scene at time t into the figure (created on first use)."""
        if self.fig is None:
            self.fig = plt.figure(figsize=self.figsize, dpi=self.dpi,
                                  facecolor=BACKGROUND)
            self.ax = self.fig.add_subplot(111, projection="3d")
        ax = self.ax
        ax.cla()
        self._style(ax, t, self.elev if elev is None else elev,
                    self.azim if azim is None else azim)

        for layer in self._static:
            layer(ax, t)
        for layer in self._dynamic:
            layer(ax, t)

        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="upper left", frameon=False, fontsize=self.font_size - 1)
        return self.fig

    # ------------------------------------------------------------- output
    def show(self):
        """Open the scene in a window (or inline in a notebook)."""
        self.render(0.0)
        plt.show()
        return self

    def save(self, path: str, dpi: int = 200) -> str:
        """Save one frame as PNG, PDF or SVG (chosen by the file extension)."""
        self.render(0.0)
        self.fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=BACKGROUND)
        return path

    def _animation(self, frames: int, camera):
        self.render(0.0)
        base_elev, base_azim = self.elev, self.azim

        def update(i):
            t = i / max(frames - 1, 1)
            if camera is None:
                elev, azim = base_elev, base_azim
            else:
                elev, azim = camera(t, base_elev, base_azim)
            self.render(t, elev=elev, azim=azim)

        return FuncAnimation(self.fig, update, frames=frames, interval=1000 / 30)

    def save_video(self, path: str, *, frames: int = 120, fps: int = 30,
                   dpi: int = 150, camera=None) -> str:
        """
        Render the animation to a file. .mp4 uses ffmpeg, .gif uses Pillow.
        camera: optional function (t, base_elev, base_azim) -> (elev, azim),
                e.g. orbit_camera(360) for one full turn.
        """
        anim = self._animation(frames, camera)
        if path.lower().endswith(".gif"):
            writer = PillowWriter(fps=fps)
        else:
            exe = shutil.which("ffmpeg")
            if exe is None:
                try:
                    import imageio_ffmpeg
                    exe = imageio_ffmpeg.get_ffmpeg_exe()
                except ImportError as err:
                    raise RuntimeError(
                        "ffmpeg not found. Install ffmpeg, or `pip install imageio-ffmpeg`, "
                        "or save as .gif instead.") from err
            mpl.rcParams["animation.ffmpeg_path"] = exe
            writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=-1,
                                  extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
        def progress(i, n):
            if (i + 1) % 20 == 0 or i + 1 == n:
                print(f"frame {i + 1}/{n}")

        anim.save(path, writer=writer, dpi=dpi,
                  savefig_kwargs={"facecolor": BACKGROUND}, progress_callback=progress)
        return path


if __name__ == "__main__":
    # Demo: a generic surface with a path, a travelling point and a turning plane.
    f = lambda x, y: np.sin(x) * np.cos(y)
    s = np.linspace(0, 2 * np.pi, 240)
    r = 2.2
    P = np.column_stack([r * np.cos(s), r * np.sin(s), 0.0 * s])
    P[:, 2] = f(P[:, 0], P[:, 1]) + 0.06

    p = Plot3D(title=lambda t: f"Surface, path and turning plane   (t = {t:.2f})",
               xlabel="x", ylabel="y", zlabel="z")
    p.surface_fn(f, xlim=(-3, 3), ylim=(-3, 3), floor_contours=True)
    p.points([[0.0, 0.0, 0.0]], labels=["origin"], on_top=True)
    print("Saved:", p.save("plot3d_static.png"))

    # Animated layers: t runs 0 -> 1 across the video.
    p.grow_curve(P, label="path")
    p.moving_point(P, label="point")
    tau = lambda t: 2 * np.pi * t
    p.dynamic_plane(point_fn=lambda t: (0.0, 0.0, 0.0),
                    normal_fn=lambda t: (0.35 * np.cos(tau(t)), 0.35 * np.sin(tau(t)), 1.0),
                    half_size=1.6, alpha=0.35)
    print("Saved:", p.save_video("plot3d_demo.mp4", frames=150, fps=30,
                                 camera=orbit_camera(360)))
