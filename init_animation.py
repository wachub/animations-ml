"""
init_animation.py

Why weight initialisation matters for depth, shown with plot3d.Plot3D.

The same 30-layer fully connected network is run four times on the same random
input. Only the weight initialisation and the activation function change:

  1. naive N(0, 0.01)   with ReLU        (the "just pick a small number" default)
  2. Xavier (Glorot)    with ReLU        (Xavier was derived for tanh/sigmoid)
  3. Xavier (Glorot)    with tanh        (the setting Xavier was derived for)
  4. He (Kaiming)       with ReLU        (derived for ReLU)

For each layer we record the distribution of pre-activations. In the video each
row is one layer, from layer 1 at the front to layer 30 at the back, and the
height is the fraction of units falling into each value bin. A narrow, tall
ridge means the signal has collapsed. A flat, wide sheet means it has survived.

Run:  python3 init_animation.py   ->  init_comparison.mp4
"""

import textwrap

import numpy as np

from plot3d import Plot3D

DEPTH = 30          # layers
WIDTH = 256         # units per layer
N_SAMPLES = 1000    # inputs in the batch
BINS = np.linspace(-8, 8, 81)   # wide enough that spread-out signals are not clipped
CENTRES = 0.5 * (BINS[:-1] + BINS[1:])

SCHEMES = [
    ("Naive N(0, 0.01), ReLU", "naive", "relu"),
    ("Xavier, ReLU", "xavier", "relu"),
    ("Xavier, tanh", "xavier", "tanh"),
    ("He, ReLU", "he", "relu"),
]


# On-screen explanation: one paragraph per scheme, plus a key to the axes.
EXPLAIN = [
    "Weights are tiny, so every layer shrinks the signal. By layer 10 almost every unit "
    "sits at about zero, and by layer 30 the spread has vanished: the input's information is gone.",
    "Xavier was derived for tanh, not ReLU. ReLU zeroes half the values, so the spread still "
    "shrinks by about 0.7 per layer. That is far slower than the naive setup, but it does shrink.",
    "Xavier was derived for tanh. The spread falls to about a quarter of its starting width by "
    "layer 10 and about an eighth by layer 30. This is much gentler than with ReLU, but tanh still shrinks it.",
    "He scales the weights to suit ReLU, which zeroes half the values. In this run the spread stays "
    "steady (about 1.4 at layer 1, 2.1 at layer 30), so the sheet stays wide all the way to the back.",
]
KEY = ("How to read: front to back = layers 1 to 30. Left to right = pre-activation value. "
       "Height = square root of the share of units at that value.")


def weight_std(init: str, fan_in: int, fan_out: int) -> float:
    if init == "naive":
        return 0.01
    if init == "xavier":
        return float(np.sqrt(2.0 / (fan_in + fan_out)))
    if init == "he":
        return float(np.sqrt(2.0 / fan_in))
    raise ValueError(init)


def run_network(init: str, activation: str, seed: int = 0):
    """Forward pass through DEPTH layers. Returns (fraction per bin for each layer, std per layer)."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((N_SAMPLES, WIDTH))      # unit-variance input
    frac = np.zeros((DEPTH, len(CENTRES)))
    stds = np.zeros(DEPTH)
    sigma = weight_std(init, WIDTH, WIDTH)
    for layer in range(DEPTH):
        W = rng.normal(0.0, sigma, (WIDTH, WIDTH))
        z = a @ W                                     # pre-activations
        counts, _ = np.histogram(np.clip(z, BINS[0], BINS[-1]), bins=BINS)
        frac[layer] = counts / counts.sum()
        stds[layer] = z.std()
        a = np.tanh(z) if activation == "tanh" else np.maximum(z, 0.0)
    return frac, stds


def main():
    runs = []
    for name, init, act in SCHEMES:
        frac, stds = run_network(init, act)
        runs.append(frac)
        print(f"{name:26s} std at layer 1: {stds[0]:.3g}   "
              f"layer 10: {stds[9]:.3g}   layer 30: {stds[-1]:.3g}")

    X, Y = np.meshgrid(CENTRES, np.arange(DEPTH))
    SECONDS_PER_SCHEME = 16        # on screen for each scheme
    FPS = 30
    DEPTH_SEG = SECONDS_PER_SCHEME * FPS   # frames per scheme
    LAYER_SWEEP = 0.7              # share of each segment spent sweeping through depth; rest holds

    def state(t):
        """Which scheme is showing at time t, and how many layers are revealed."""
        pos = t * len(SCHEMES)
        s = min(int(pos), len(SCHEMES) - 1)
        local = pos - s
        u = min(1.0, local / LAYER_SWEEP)
        k = max(1, int(round(u * (DEPTH - 1))))   # index of the last revealed layer
        return s, k

    def surface(t):
        s, k = state(t)
        # square root compresses the tall collapsed spike so the spread-out cases stay visible
        return X[:k + 1], Y[:k + 1], np.sqrt(runs[s][:k + 1])

    def title(t):
        s, k = state(t)
        return f"{SCHEMES[s][0]}\nlayer {k + 1} of {DEPTH}"

    p = Plot3D(title=title,
               xlabel="pre-activation value", ylabel="layer",
               zlabel="√(fraction of units)",
               xlim=(-8, 8), ylim=(0, DEPTH - 1), zlim=(0, 1),
               elev=28, azim=-62, box_aspect=(1.6, 1.5, 0.75), figsize=(9, 7.5))
    p.dynamic_surface(surface, vrange=(0.0, 1.0))

    def caption(ax, t):
        s, _ = state(t)
        text = textwrap.fill(EXPLAIN[s], 95) + "\n\n" + textwrap.fill(KEY, 95)
        ax.text2D(0.5, -0.16, text, transform=ax.transAxes, ha="center", va="top",
                  fontsize=10, color="#1f2328", linespacing=1.4)
    p.add_dynamic(caption)
    p.render(0.0)                       # create the figure so the layout can be adjusted
    p.fig.subplots_adjust(bottom=0.3)   # leave room under the plot for the caption

    p.save_video("init_comparison.mp4", frames=DEPTH_SEG * len(SCHEMES), fps=FPS, dpi=120,
                 camera=lambda t, e, a: (e, a + 25 * np.sin(2 * np.pi * t)))


if __name__ == "__main__":
    main()
