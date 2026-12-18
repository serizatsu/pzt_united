# %% [markdown]
# # How domains switch in PZT: the experiment analysis
#
# This notebook analyses time-resolved PFM movies of a PZT ceramic, recorded while the tip bias was stepped. It uses **no physics simulation**; the simulation is in `phase_field_pzt.ipynb`.
#
# Each section derives its equation first, then applies it. The same movies were also analysed within the team with separate code ("separate analysis" below). The last table puts the numbers of both beside each other, also where they differ.
#
# | Section | Question |
# |---|---|
# | 1 | How does a PFM signal become a domain map, and how much does the map depend on the procedure? |
# | 2 | How much switches, and do walls move or do new domains appear? |
# | 3 | At which bias does each grain and each pixel switch, and is it different near a grain boundary? |
# | 4 | Does the switching bias follow the lamellae? |
# | 5 | Does the area remember the first loop? |
# | 6 | Can one curve describe how much has switched? (KAI) |
# | 7 | How fast does switching happen near grain boundaries? (survival analysis) |
# | 8 | Does switching come in bursts, and do walls move faster along the lamellae? |
# | 9 | Can a model predict pixel by pixel where switching happens? With time frames of the moving walls |
#
# Data: Zenodo, DOI 10.5281/zenodo.23320090. Two series are used. **CC**: 4 um area, 81 frames, bias 0 to +10.5 to -9.5 to 0 V. **HH**: another area, 10 um, 39 frames, +1 to +11.5 V with steps back.
# The frames in `experiment_frames.npz` are aligned (drift removed) and stored with 8 bits. Grain boundaries were drawn by hand on the topography.
#
# **To run it:** keep `experiment_frames.npz` in the same folder. It needs numpy, scipy and matplotlib, and takes about half a minute.
#
# Colours: red is the state that is the majority in the first CC frame (up), blue is the other one (down). Positive bias drives red to blue.

# %%
import time
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi
from scipy.optimize import least_squares, minimize

data = np.load("experiment_frames.npz")
CMAP = ListedColormap(["#86b6ef", "#e5776f"])
report = []                                              # rows of the comparison at the end: (quantity, this notebook, separate analysis)
t_start = time.time()

# %% [markdown]
# ## 1. From the PFM signal to a domain map
#
# **Equation.** The tip measures an amplitude $A$ and a phase $\varphi$. Together they are one complex number $z=Ae^{i\varphi}$. Up and down domains respond with the same strength and opposite sign, $\pm d$. The electrostatic force between tip and
# sample adds a background $b_k$ that is the same for the whole frame $k$ and changes with the bias:
#
# $$z_k(\mathbf x)=b_k+s(\mathbf x)\,d+\text{noise},\qquad s=\pm1$$
#
# In the plane of complex numbers the pixels of one frame form two clouds, at $b_k+d$ and $b_k-d$. Three steps give the state:
#
# 1. Project on the line through the two clouds of the first frame: $p_k=\mathrm{Re}(z_k\hat u^*)$.
# 2. The middle between the clouds is the background, $c_k=\tfrac12(\mu_{\rm red}+\mu_{\rm blue})$, and their distance is $\Delta_k=\mu_{\rm red}-\mu_{\rm blue}$.
# 3. The normalized response is $R_k=(p_k-c_k)/(\Delta_k/2)$: about +1 for red and -1 for blue.
#
# The sign of the raw signal fails as soon as $|b_k|>|d|$, because then both clouds lie on the same side of zero. This happens in CC at negative bias.
#
# **Rules.** Two Gaussians are fitted to each frame. A frame is trusted if the clouds are well separated ($\sqrt2\,\Delta/\sqrt{\sigma_1^2+\sigma_2^2}>2$), if $\Delta$ differs by less than 70 % from the first frame (the separate analysis uses 60 %; with our alignment of the frames
# that would reject the last nine frames), and if $c_k$ is close to its neighbours in time. Otherwise $c_k$ and $\Delta_k$ are interpolated in time. A pixel changes state only when $|R|>0.35$. Patches below 20 pixels are removed.
# For HH the two clouds are always well separated, so every frame is simply split into two clusters.

# %%
def two_gaussians(x, n=200):
    """Means, widths and weight of a two-Gaussian mixture (expectation-maximization)."""
    (a, b), sa, sb, w = np.percentile(x, [15, 85]), x.std() / 2, x.std() / 2, 0.5
    for _ in range(n):
        pa, pb = w * np.exp(-0.5 * ((x - a) / sa) ** 2) / sa, (1 - w) * np.exp(-0.5 * ((x - b) / sb) ** 2) / sb
        r = pa / (pa + pb + 1e-300)
        w, a, b = r.mean(), (r * x).sum() / r.sum(), ((1 - r) * x).sum() / (1 - r).sum()
        sa, sb = np.sqrt((r * (x - a) ** 2).sum() / r.sum()) + 1e-3, np.sqrt(((1 - r) * (x - b) ** 2).sum() / (1 - r).sum()) + 1e-3
    return (a, b, sa, sb, w) if a < b else (b, a, sb, sa, 1 - w)

EIGHT = np.ones((3, 3))

def drop_small(red, size=20):
    """Remove patches of either state that are smaller than `size` pixels."""
    for state in (True, False):
        lab, n = ndi.label(red == state, EIGHT)
        if n:
            small = np.isin(lab, np.flatnonzero(np.bincount(lab.ravel()) < size)) & (lab > 0)
            red = np.where(small, not state, red)
    return red

class Series:
    def __init__(self, tag):
        g = lambda k: data[f"{tag}_{k}"]
        lo, hi = g("lo")[:, None, None], g("hi")[:, None, None]
        self.p, self.V, self.t = lo + g("signal") / 255.0 * (hi - lo), g("V").astype(float), g("t")
        self.ok, self.px, self.grain = g("valid"), float(g("pixel_nm")), g("grains").astype(int)
        self.d_gb = ndi.distance_transform_edt(~g("boundary")) * self.px                      # distance to a grain boundary, nm
        self.stripe, self.strength = np.radians(g("lamella_deg").astype(float)), g("lamella_strength") / 255.0      # direction and clearness of the lamellae
        self.um2 = (self.px / 1000) ** 2
    def share(self, red):
        return np.array([r[self.ok].mean() for r in red])

CC, HH = Series("CC"), Series("HH")

# CC: background correction
fit = np.array([two_gaussians(p[CC.ok][::3]) for p in CC.p])
c_raw, gap = 0.5 * (fit[:, 0] + fit[:, 1]), fit[:, 1] - fit[:, 0]
clear = (np.sqrt(2) * gap / np.hypot(fit[:, 2], fit[:, 3]) > 2) & (np.abs(gap - gap[0]) < 0.7 * gap[0])
trust = clear
for _ in range(2):                                                                            # c must be close to its neighbours in time
    near = [np.median(c_raw[max(0, k - 3):k + 4][trust[max(0, k - 3):k + 4]]) if trust[max(0, k - 3):k + 4].any() else np.nan for k in range(81)]
    trust = clear & (np.abs(c_raw - near) < 0.3 * gap[0] / 2)
frames = np.arange(81)
c, D = np.interp(frames, frames[trust], c_raw[trust]), np.interp(frames, frames[trust], gap[trust])
CC.R = np.array([ndi.median_filter((CC.p[k] - c[k]) / (D[k] / 2), 3) for k in range(81)])
def follow(R, skip=()):
    """Domain maps through the movie; frames in `skip` keep the map of the frame before."""
    red = [drop_small(R[0] > 0)]
    for k in range(1, len(R)):
        red.append(red[-1] if k in skip else drop_small(np.where(R[k] > 0.35, True, np.where(R[k] < -0.35, False, red[-1]))))
    return np.array(red)
CC.red = follow(CC.R)

# HH: two clusters per frame
HH.red = []
for p in HH.p:
    a, b = np.percentile(p[HH.ok], [20, 80])
    for _ in range(50):
        m = 0.5 * (a + b); a, b = p[HH.ok & (p < m)].mean(), p[HH.ok & (p >= m)].mean()
    HH.red.append(drop_small(ndi.median_filter((p > 0.5 * (a + b)).astype(np.uint8), 3) > 0))
HH.red = np.array(HH.red)

fC, fH = CC.share(CC.red), HH.share(HH.red)
print("CC frames with an interpolated background:", [int(k) for k in frames[~trust]])
print("CC background / half distance of the clouds, largest:", np.round(np.abs(c / (D[0] / 2)).max(), 1))
print("CC red share at 0, +10.5, 0, -9.5, 0 V:", np.round(fC[[0, 21, 42, 61, 80]], 2)); print("HH red share, first and last frame:", np.round(fH[[0, -1]], 2))
report += [("CC red share at 0 / +10.5 / 0 / -9.5 / 0 V", " / ".join(f"{x:.2f}" for x in fC[[0, 21, 42, 61, 80]]), "0.73 / 0.20 / 0.15 / 0.32 / 0.43"), ("HH red share, first / last frame", f"{fH[0]:.2f} / {fH[-1]:.2f}", "0.34 / 0.12")]

# %%
fig, ax = plt.subplots(2, 6, figsize=(13, 4.6), layout="constrained")
for j, k in enumerate((0, 10, 21, 42, 61, 80)):
    ax[0, j].imshow(CC.p[k] > 0, cmap=CMAP, origin="lower"); ax[1, j].imshow(CC.red[k], cmap=CMAP, origin="lower")
    ax[1, j].contour(CC.grain, levels=[1.5, 2.5], colors="k", linewidths=0.6); ax[0, j].set_title(f"frame {k}, {CC.V[k]:+.1f} V", fontsize=10)
ax[0, 0].set_ylabel("sign of the raw signal"); ax[1, 0].set_ylabel("background removed")
for a in ax.ravel(): a.set(xticks=[], yticks=[])
plt.show()
fig, ax = plt.subplots(1, 6, figsize=(13, 2.4), layout="constrained")
for a, k in zip(ax, (0, 7, 15, 22, 30, 38)):
    a.imshow(HH.red[k], cmap=CMAP, origin="lower"); a.contour(HH.grain, levels=np.arange(1.5, 6), colors="k", linewidths=0.5); a.set(xticks=[], yticks=[]); a.set_title(f"HH frame {k}, {HH.V[k]:+.1f} V", fontsize=10)
plt.show()

# %% [markdown]
# ### Two versions of the maps
#
# How far does a map depend on the procedure? We compare the maps above with a second version, made from the same frames by a second program. It also takes the middle between the two clouds as the background and changes a state only when the corrected signal clearly
# crosses to the other side, but it aligns the frames in its own way and keeps small patches. The second version is stored in the data file. It is used for the model comparison in CC (`pixel_plus_phase_field.ipynb`), near the grain boundaries (section 3) and for the lamellae (section 4).
#
# The measure is the **overlap of the switched area**: the area that has switched in both versions, divided by the area that has switched in at least one of them. No model can be expected to agree better with the measurement than two versions of the measurement agree with
# each other.

# %%
maps2 = {"CC": np.unpackbits(data["CC_maps2"], axis=-1).astype(bool), "HH": np.unpackbits(data["HH_maps2"], axis=-1).astype(bool)}

def overlap(switched_a, switched_b, ok):
    return (switched_a & switched_b & ok).sum() / ((switched_a | switched_b) & ok).sum()

for name, s, ok, start, steps, back in (("CC forward, frames 13 to 21", CC, CC.ok, 0, range(13, 22), False), ("HH forward, frames 27 to 38", HH, HH.ok & data["HH_valid2"], 0, range(27, 39), False), ("CC return, frames 62 to 80", CC, CC.ok, 42, range(62, 81), True)):
    A, B = (s.red, maps2["CC" if s is CC else "HH"]) if not back else (~s.red, ~maps2["CC"])                     # switched: red to blue, on the return blue to red
    print(f"{name}: overlap of the two versions {np.mean([overlap(A[start] & ~A[k], B[start] & ~B[k], ok) for k in steps]):.2f}")

# %% [markdown]
# **Caution.** The correction assumes one background per frame. In the largest CC grain a small part of the background also follows the lamellae. It does not affect how much switches, but it makes the lamella pattern of the return sweep uncertain.
#
# ## 2. How much switches: wall motion or new domains?
#
# **Equation.** If a wall of length $L$ moves by a distance $d$, it sweeps the area $A=Ld$. So from two frames we get the mean wall displacement, without following any single wall:
#
# $$d=\frac{A_{\rm switched}}{L},\qquad v=\frac{d-d_{\rm jitter}}{\Delta t}$$
#
# Noise moves walls back and forth. The area that switches the wrong way gives this jitter $d_{\rm jitter}$. On a pixel grid the length is $L=\tfrac{\pi}{4}\times$ (number of neighbouring pixel pairs in different states), because a slanted line crosses
# $4/\pi$ times more pixel edges than its true length, averaged over all directions.
# A switched patch that starts more than 3 pixels from any wall counts as a **new domain**.

# %%
def wall_motion(s, red, steps, driven):
    """Per step: area switched in the driven direction, the other way (um^2), wall length (um), area of new domains (um^2)."""
    out = []
    for k in steps:
        a, b = red[k] == driven, red[k + 1] == driven
        fwd, back = a & ~b & s.ok, ~a & b & s.ok
        pairs = ((a[1:] != a[:-1]) & s.ok[1:] & s.ok[:-1]).sum() + ((a[:, 1:] != a[:, :-1]) & s.ok[:, 1:] & s.ok[:, :-1]).sum()
        dist = ndi.distance_transform_edt(a)                                          # distance to the switched state
        lab, n = ndi.label(fwd, EIGHT)
        idx = np.arange(1, n + 1)
        new = ndi.sum(fwd, lab, idx)[ndi.minimum(dist, lab, idx) > 3].sum() if n else 0
        out.append((fwd.sum() * s.um2, back.sum() * s.um2, np.pi / 4 * pairs * s.px / 1000, new * s.um2))
    return np.array(out).T

A, B, L, N = wall_motion(HH, HH.red, range(38), True)
d, jitter = 1000 * A / L, np.median(1000 * B / L)
at85 = [k for k in range(38) if HH.V[k + 1] == 8.5 and k + 1 > np.flatnonzero(HH.V == 8.5)[0]]
Ac, Bc, Lc, Nc = wall_motion(CC, CC.red, range(21), True)
Ar, Br, Lr, Nr = wall_motion(CC, CC.red, range(42, 80), False)
print(f"HH: median wall displacement up to +8.5 V {np.median(d[HH.V[1:] <= 8.5]):.0f} nm per frame, jitter {jitter:.0f} nm")
print("HH at +8.5 V, first visit and revisits:", np.round(1000 * A / L, 1)[[np.flatnonzero(HH.V == 8.5)[0] - 1] + at85], "nm per frame")
print(f"New domains, share of the switched area: HH {N.sum() / A.sum():.1%}, CC forward {Nc.sum() / Ac.sum():.1%}, CC return {Nr.sum() / Ar.sum():.1%}")
v85 = 1000 * (A / L)[[k - 1 for k in np.flatnonzero(HH.V == 8.5)]]
report += [("HH wall displacement at +8.5 V, visit by visit (nm)", " / ".join(f"{x:.1f}" for x in v85), "15.6 / 12.3 / 9.5 / 6.2"), ("HH wall jitter (nm per frame)", f"{jitter:.0f}", "5"),
           ("new domains, share of the switched area: CC return", f"{Nr.sum() / Ar.sum():.0%}", "16 %"), ("new domains per frame, share of the area: HH forward", f"{np.mean(N) / (HH.ok.sum() * HH.um2):.3%}", "0.01 to 0.02 %")]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2), layout="constrained")
ax[0].plot(CC.V[:43], fC[:43], "-", color="#b3361f", lw=2, label="0 to +10.5 to 0 V"); ax[0].plot(CC.V[42:], fC[42:], "-", color="#2a78d6", lw=2, label="0 to -9.5 to 0 V")
ax[0].set(xlabel="bias (V)", ylabel="red share of the area", title="CC: the loop", ylim=(0, 1)); ax[0].legend(frameon=False, fontsize=9)
ax[1].plot(range(1, len(v85) + 1), v85, "o-", color="#2a78d6"); ax[1].axhline(jitter, color="#52514e", ls=":"); ax[1].set(xlabel="visit of +8.5 V", ylabel="wall displacement (nm per frame)", title="HH: slower when the bias returns (dotted: jitter)", ylim=(0, None), xticks=range(1, len(v85) + 1))
ax[2].bar(["HH\nforward", "CC\nforward", "CC\nreturn"], [100 * N.sum() / A.sum(), 100 * Nc.sum() / Ac.sum(), 100 * Nr.sum() / Ar.sum()], color="#2a78d6", width=0.55); ax[2].set(ylabel="% of the switched area", title="switched as new domains")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# Forward switching is the motion of existing walls. The walls slow down when the same bias returns: from 14 to 6 nm per frame over four visits, and 7 nm at the fifth. On the return sweep part of the area switches as new domains, and switching goes on after the bias has turned around.
#
# ## 3. Switching bias of grains and pixels
#
# **Equation.** A pixel with a symmetric loop switches at $+V_c$ and $-V_c$. A built-in bias $V_{\rm shift}$ moves both by the same amount: $V_f=V_{\rm shift}+V_c$ and $V_r=V_{\rm shift}-V_c$. So
#
# $$V_{\rm shift}=\tfrac12(V_f+V_r),\qquad V_c=\tfrac12(V_f-V_r)$$
#
# $V_f$ is the bias of the first switch red to blue and $V_r$ that of the first switch back. The **grain bias** $V_g$ is the bias at which half of the red area of the grain has switched, using the early frames only (HH up to 26, CC up to 12).
# If a grain has not reached one half by then, the value is extrapolated beyond the largest bias so far, as in the separate analysis. These grains are marked with * in the output; their value only means "harder to switch than the others".

# %%
def first_change(red, start, stop, to_red):
    """First frame in (start, stop] where the pixel has the new state; 0 if never."""
    hit = red[start + 1:stop + 1] == to_red
    return np.where(hit.any(0), hit.argmax(0) + start + 1, 0)

def grain_bias(s, last):
    out = {}
    Vmax = np.maximum.accumulate(s.V)
    for g in np.unique(s.grain[s.grain > 0]):
        m = (s.grain == g) & s.ok & s.red[0]
        gone = np.array([(~s.red[k][m]).mean() for k in range(last + 1)])
        out[g] = (Vmax[np.argmax(gone >= 0.5)] if gone.max() >= 0.5 else Vmax[last] + 2 * (0.5 - gone[-1])), gone[-1]
    return out

VgH, VgC = grain_bias(HH, 26), grain_bias(CC, 12)
for name, Vg in (("HH", VgH), ("CC", VgC)):
    print(f"grain bias V_g, {name}:", ", ".join(f"grain {g}: {v:.1f} V{'' if f >= 0.5 else '* (' + format(f, '.0%') + ' switched)'}" for g, (v, f) in Vg.items()))
kf, kr = first_change(CC.red, 0, 21, False), first_change(CC.red, 42, 61, True)
fwd = CC.ok & CC.red[0] & (kf > 0); back = fwd & ~CC.red[42] & (kr > 0)
Vf, Vr = CC.V[kf], CC.V[kr]
print(f"CC: {fwd.sum() / (CC.ok & CC.red[0]).sum():.0%} of the red pixels switch forward (median V_f {np.median(Vf[fwd]):+.1f} V); {back.sum() / fwd.sum():.0%} of them return by -9.5 V")
print(f"So the median V_r is below -9.5 V, and the median loop shift is at or below {(np.median(Vf[fwd]) - 9.5) / 2:.1f} V")
rng_ = lambda d: f"{min(v[0] for v in d.values()):.1f} to {max(v[0] for v in d.values()):.1f} V{'*' if min(v[1] for v in d.values()) < 0.5 else ''}"
report += [("grain bias, HH", rng_(VgH), "3.0 to 9.6 V"), ("grain bias, CC", rng_(VgC), "5.0 to 7.0 V"), ("CC median forward bias", f"{np.median(Vf[fwd]):+.1f} V", "+5.5 V"), ("CC, returned by -9.5 V", f"{back.sum() / fwd.sum():.0%}", "25 %")]

# %% [markdown]
# ### Near a grain boundary
#
# Does a pixel close to a grain boundary switch at the same bias as one farther away? We compare the share of the first red area that has switched at the largest bias (+10.5 V), within 150 nm of a boundary and farther away, grain by grain, with the second version of the maps.

# %%
red2 = maps2["CC"]
for g in np.unique(CC.grain[CC.grain > 0]):
    m = red2[0] & data["CC_valid2"] & (CC.grain == g); near = CC.d_gb <= 150
    print(f"CC grain {g}: switched at +10.5 V {(~red2[21])[m & near].mean():.0%} within 150 nm of a grain boundary, {(~red2[21])[m & ~near].mean():.0%} farther away")

# %% [markdown]
# In the two grains that switch, pixels near a boundary lag behind. The third grain hardly switches at all. Section 7 asks the same question for the whole sweep and also for HH.
#
# ### The microstructure behind it
#
# The figure below is from the separate analysis. The same two areas are shown twice, so that each map can be read against the other.
#
# ![Microstructure of areas HH and CC, and the bias at which each pixel first switched](figures/microstructure_and_first_switch.jpg)
#
# **(a, b) What is in the material.** Grey: slope of the topography in the first frame. Red: grain boundaries, drawn by hand. Green: twin walls (lamellae) found by a detector. Yellow: raised islands.
# **(c, d) When each pixel switched.** Colour: bias at which a pixel that is red in the first frame first turned blue. Grey with a magenta outline: never switched. Labels: grain and its switching bias. Two values are extrapolated, because less than half of
# the grain has switched by then: 9.6 V (HH, G3) and 7.0 V (CC, G2).
#
# **What to look for**
#
# - **Grains:** the colour changes at the grain boundaries. Each grain has its own switching bias, and G2 in CC hardly switches.
# - **Lamellae:** inside a grain the colour runs in stripes along the lamellae of panels (a, b). The wall advances along them.
# - **Order:** the colour goes from dark to bright *away from the white areas*. Switching starts at the existing walls and moves into the red domain.
# - **Boundaries:** the last pixels to switch, and those that never do, often lie at a grain boundary.
#
# The twin-wall detector is not part of this notebook, and the biases differ slightly from ours because the maps are made separately (second CC grain: 5.0 V in the figure, 5.5 V above). The grains carry other numbers here:
#
# | Area | this notebook | figure |
# |---|---|---|
# | HH | 1, 2, 3, 4, 5, 6 | G2, G3, G1, G5, G0, G4 |
# | CC | 1, 2, 3 | G0, G1, G2 |
#
# ## 4. Does the switching bias follow the lamellae?
#
# **Idea.** The lamellae make the surface rise and fall with a period of about 230 nm. The height image therefore gives every pixel a position in the lamella period, written as an angle: $\phi=0$ on a ridge, $\phi=\pm180^\circ$ in a groove. We sort the pixels
# of the largest area with parallel lamellae in CC into eight parts of the period and take the mean bias of the first switch in each part, $\bar V_j$. The size of the effect is
#
# $$\Delta V=\max_j\bar V_j-\min_j\bar V_j$$
#
# **Chance level (stripes in other directions).** Neighbouring pixels switch together, so $\Delta V$ is never exactly zero, even without any relation to the lamellae. We repeat the analysis with 2000 stripe patterns of the same period, turned by 30 to 150 degrees against the lamellae
# and shifted at random. For 95 % of them $\Delta V$ stays below the chance level. $p$ is the share of these patterns with a $\Delta V$ as large as the measured one.
#
# **When has a pixel switched?** Two criteria are compared: the corrected signal has clearly crossed to the other side ($R<-0.35$), or it has just crossed zero ($R<0$).

# %%
region, phase = data["lamella_region"], data["lamella_phase"].astype(float)
deg, period = float(data["lamella_deg"]), float(data["lamella_period_nm"]) / CC.px                  # direction of the lamellae, period in pixels
edges = np.linspace(-np.pi, np.pi, 9)

def by_phase(value, use, ph):
    j = np.clip(np.digitize(ph[use], edges) - 1, 0, 7)
    return np.bincount(j, value[use], 8) / np.bincount(j, minlength=8)

def lamella_effect(value, use, draws=2000):
    """Mean value in the eight parts of the period, its range, and the range for stripes in other directions."""
    rng, (yy, xx), other = np.random.default_rng(0), np.mgrid[:256, :256], []
    for _ in range(draws):
        a = np.radians(deg + 90 + rng.uniform(30, 150))
        other.append(np.ptp(by_phase(value, use, np.angle(np.exp(1j * (2 * np.pi / period * (xx * np.cos(a) + yy * np.sin(a)) + rng.uniform(0, 2 * np.pi)))))))
    mean = by_phase(value, use, phase)
    return mean, np.ptp(mean), np.percentile(other, 95), np.mean(np.array(other) >= np.ptp(mean))

below_zero = np.unpackbits(data["CC_below_zero"], axis=-1).astype(bool)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained", width_ratios=(1, 1.6))
ax[0].imshow(data["CC_relief"], cmap="gray", origin="lower"); ax[0].contour(region, levels=[0.5], colors="#eda100", linewidths=1.5); ax[0].set(xticks=[], yticks=[], title="area with parallel lamellae")
for name, switched, color in (("clearly on the other side", ~red2[:22], "#2a78d6"), ("just across zero", below_zero, "#eb6834")):
    k = first_change(~switched, 0, 21, False)
    use = region & red2[0] & (k > 0)
    mean, size, chance, p = lamella_effect(CC.V[k], use)
    print(f"{name:27s}: {use.sum()} pixels, the mean bias varies by {size:.2f} V over one lamella period; chance level {chance:.2f} V, p {'<' if p == 0 else '='} {max(p, 1 / 2000):.4f}")
    ax[1].plot(np.degrees(edges[:-1]) + 22.5, mean, "o-", color=color, lw=2, label=f"{name}: {size:.2f} V (chance level {chance:.2f} V)")
ax[1].set(xlabel="position in the lamella period (degrees; 0: ridge, ±180: groove)", ylabel="mean bias of the first switch (V)", xticks=[-180, -90, 0, 90, 180], xlim=(-180, 180)); ax[1].legend(frameon=False, fontsize=9); ax[1].spines[["top", "right"]].set_visible(False)
ax[1].set_ylim(5.0, 6.35)
plt.show()

# %% [markdown]
# The switching bias follows the lamellae on the forward sweep. The size of the effect depends on the criterion, so we give a range, 0.26 to 0.42 V. With both criteria the pixels on the same side of a ridge switch last. The model behind a possible explanation is in `phase_field_pzt.ipynb`.
#
# ## 5. Does the area remember the first loop?
#
# The series DD was recorded right after CC on the same area, with twice the bias. We take the pixels that switched forward and back in CC and ask at which bias they switch forward again in DD. Without a memory they would switch at the same bias as the first time.
#
# The signals of up and down domains overlap in most DD frames, so DD gives no reliable domain maps. We use **step events** instead: the frame in which the signal of a single pixel jumps, with a jump of at least five times the noise. The program that finds the steps is not part of this
# notebook; its output (one frame number per pixel and sweep) is stored in the data file.

# %%
V2, first_step, back_step, again_step = data["event_V"], data["event_first"], data["event_back"], data["event_again"]      # bias of CC and DD in one list; frame of the step, 0: no step
both = (first_step > 0) & (back_step > 0)
again = both & (again_step > 0)
early = again & (V2[again_step] < V2[:62].max())
print(f"{both.sum()} pixels switched forward and back in CC; a second forward step is found in {again.sum() / both.sum():.0%} of them")
print(f"median bias of the first forward step {np.median(V2[first_step][both]):+.1f} V, of the second {np.median(V2[again_step][again]):+.1f} V")
print(f"switched again below the largest bias of the first loop ({V2[:62].max():+.1f} V): {early.sum() / both.sum():.1%}")

# %% [markdown]
# Almost no pixel switches again before the bias exceeds the largest value of the first loop. The area has kept a memory of the first loop. The phase-field model needs its memory term to reproduce this, see `phase_field_pzt.ipynb`.
#
# ## 6. One curve for the switched share: KAI
#
# **Derivation.** Let domains start at random places and grow freely, through each other. The area they would cover, counted with overlaps, is the extended share $P_{\rm ext}$. A new piece of it only counts where nothing has switched yet, so
# $dP=(1-P)\,dP_{\rm ext}$, which gives $P=1-e^{-P_{\rm ext}}$. If the radius grows linearly in time in $n$ dimensions, $P_{\rm ext}=(t/t_0)^n$:
#
# $$P(t)=1-\exp\!\big[-(t/t_0)^n\big]\qquad\text{(Kolmogorov, Avrami, Ishibashi)}$$
#
# Here the bias is stepped, so the clock $t_0$ changes from frame to frame. Switching gets faster with bias as $t_0(V)=\tau_\infty e^{\alpha/V}$ (Merz). We add the progress of all frames, and let only a share $P_{\max}$ switch at all:
#
# $$P_k=P_{\max}\Big\{1-\exp\Big[-\Big(\sum_{j\le k}\frac{\Delta t_j}{\tau_\infty e^{\alpha/V_j}}\Big)^{n}\Big]\Big\}$$
#
# KAI says how much switches. It cannot say where.

# %%
def kai(p, V, dt):
    lt, al, n, pm = p
    rate = np.where(V > 0, dt * np.exp(-np.clip(lt + al / np.maximum(V, 1e-9), -50, 50)), 0)
    return pm * (1 - np.exp(-np.cumsum(rate) ** n))

def fit_kai(P, V, dt, use, free_max=True):
    best = None
    for lt in (2, 6, 10, 14):
        for al in (5, 20, 60):
            lo, hi = [0, 1, 0.3, 0.05 if free_max else 1 - 1e-9], [40, 200, 6, 1]
            r = least_squares(lambda q: (kai(q, V, dt) - P)[:use], [lt, al, 1.0, 0.8 if free_max else 1 - 5e-10], bounds=(lo, hi))
            best = r if best is None or r.cost < best.cost else best
    return best.x

steps = lambda t: np.r_[np.median(np.diff(t)), np.diff(t)]
curves = {"HH forward": (1 - fH / fH[0], HH.V, steps(HH.t), fH[0], 27), "CC forward": (1 - fC[:22] / fC[0], CC.V[:22], steps(CC.t)[:22], fC[0], 13),
          "CC return": ((fC[42:] - fC[42]) / (1 - fC[42]), -CC.V[42:], steps(CC.t)[42:], 1 - fC[42], 20)}
theirs = {"HH forward": ("0.30", "0.54", "0.002", "0.012"), "CC forward": ("0.30", "2.29", "0.003", "0.037"), "CC return": ("0.57", "0.57", "0.009", "0.034")}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2), layout="constrained")
for a, (name, (P, V_, dt, scale, use)) in zip(ax, curves.items()):
    q3, q4, qe = fit_kai(P, V_, dt, len(P), False), fit_kai(P, V_, dt, len(P)), fit_kai(P, V_, dt, use)
    err = scale * np.abs(kai(q4, V_, dt) - P).mean(); held = scale * np.abs(kai(qe, V_, dt) - P)[use:].mean()
    print(f"{name:11s} all red can switch: n = {q3[2]:.2f};  with P_max: n = {q4[2]:.2f}, P_max = {q4[3]:.2f}, error {err:.3f};  fitted to the early frames, error on the rest {held:.3f}")
    report += [(f"KAI, {name}: n without / with P_max", f"{q3[2]:.2f} / {q4[2]:.2f}", f"{theirs[name][0]} / {theirs[name][1]}"), (f"KAI, {name}: error, whole curve / later frames", f"{err:.3f} / {held:.3f}", f"{theirs[name][2]} / {theirs[name][3]}")]
    a.plot(P, "o", ms=4, color="#1a1a19", label="measured"); a.plot(kai(q4, V_, dt), "-", lw=2, color="#2a78d6", label="KAI, whole curve"); a.plot(kai(qe, V_, dt), "--", lw=1.5, color="#eb6834", label="KAI, early frames only")
    a.axvline(use - 0.5, color="#b5b3aa", lw=1); a.set(title=name, xlabel="frame of the branch", ylabel="switched share"); a.legend(frameon=False, fontsize=8); a.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# ## 7. Rates near grain boundaries: survival analysis
#
# **Equation.** Treat every red pixel as a patient and its first switch as the event. The **hazard** $h(t)$ is the rate of switching for a pixel that has not switched yet. Properties $x_j$ of the pixel multiply the rate:
#
# $$h(t\,|\,\mathbf x)=h_{0,g}(t)\,e^{\boldsymbol\beta\cdot\mathbf x}$$
#
# $h_{0,g}(t)$ is the unknown common rate of grain $g$; it contains the bias history. It drops out if we only ask, at each switch, *which* of the pixels still at risk was the one that switched:
#
# $$\mathcal L(\boldsymbol\beta)=\prod_{\rm events}\frac{e^{\boldsymbol\beta\cdot\mathbf x_i}}{\sum_{j\ \rm still\ red,\ same\ grain}e^{\boldsymbol\beta\cdot\mathbf x_j}}\qquad\text{(Cox)}$$
#
# $e^{\beta_j}$ is the **hazard ratio**: how many times faster switching is with property $j$. Pixels that never switch are used correctly: they stay in the sum to the end.
#
# With a rate $h(t)=\tfrac{k}{\lambda}(t/\lambda)^{k-1}$ the share not yet switched is $S(t)=e^{-(t/\lambda)^k}$ (Weibull). This is KAI with $n=k$, now for one grain.
#
# **Properties used:** within 150 nm of a grain boundary; inside an area with clear lamellae; distance to the nearest wall in the first frame. The separate analysis uses a map of detected twin walls for the second one. We do not have that detector, so we use the clearness of the
# lamella texture in the topography instead, cut so that 55 % of the CC area counts, as in the separate analysis. **This stand-in is not the same map.**

# %%
CUT = np.quantile(CC.strength[CC.ok], 0.45)

def cox(T, E, X, G, rounds=12):
    """Cox fit with separate base rates per group G; ties handled after Efron."""
    beta = np.zeros(X.shape[1])
    blocks = [(X[(G == g) & (T >= t)], X[(G == g) & (T == t) & E]) for g in np.unique(G) for t in np.unique(T[(G == g) & E])]
    for _ in range(rounds):
        grad, hess = np.zeros(len(beta)), np.zeros((len(beta),) * 2)
        for risk, ev in blocks:
            w, we = np.exp(risk @ beta), np.exp(ev @ beta)
            s0, s1, s2 = w.sum(), w @ risk, (risk * w[:, None]).T @ risk
            e0, e1, e2 = we.sum(), we @ ev, (ev * we[:, None]).T @ ev
            u = np.arange(len(ev)) / len(ev)
            d0 = s0 - u * e0; m = (s1 - u[:, None] * e1) / d0[:, None]
            grad += ev.sum(0) - m.sum(0)
            hess += s2 * (1 / d0).sum() - e2 * (u / d0).sum() - m.T @ m
        beta = beta + np.linalg.solve(hess + 1e-9 * np.eye(len(beta)), grad)
    return beta

def survival(s, start, stop, driven, name, theirs, seed=0):
    pick = np.zeros_like(s.ok); pick[::4, ::4] = True
    m = pick & s.ok & (s.red[start] == driven) & (s.grain > 0)
    k = first_change(s.red, start, stop, not driven)[m]
    T, E = np.where(k > 0, s.t[np.maximum(k, 0)], s.t[stop]) - s.t[start], k > 0
    wall = ndi.distance_transform_edt(s.red[start] == driven) * s.px
    X = np.c_[s.d_gb[m] < 150, s.strength[m] > CUT, np.log2(1 + wall[m] / 50)].astype(float); G = s.grain[m]
    yy, xx = np.nonzero(m); block = (yy * s.px // 500).astype(int) * 1000 + (xx * s.px // 500).astype(int)      # resample tiles of 0.5 um, neighbours are not independent
    beta, rng, boot = cox(T, E, X, G), np.random.default_rng(seed), []
    tiles = [np.flatnonzero(block == b) for b in np.unique(block)]
    for _ in range(100):
        i = np.concatenate([tiles[j] for j in rng.integers(0, len(tiles), len(tiles))])
        boot.append(cox(T[i], E[i], X[i], G[i], 6))
    lo, hi = np.exp(np.percentile(boot, [2.5, 97.5], axis=0))
    print(f"\n{name}: {m.sum()} pixels, {E.mean():.0%} switched")
    for j, lab in enumerate(("within 150 nm of a grain boundary", "clear lamellae (stand-in)", "twice as far from the first wall")):
        print(f"   {lab:36s} rate x {np.exp(beta[j]):.2f}  [{lo[j]:.2f}, {hi[j]:.2f}]    separate analysis {theirs[j]}")
        report.append((f"hazard ratio, {name}: {lab}", f"{np.exp(beta[j]):.2f} [{lo[j]:.2f}, {hi[j]:.2f}]", theirs[j]))
    one = np.ones_like(G); crude = [np.exp(cox(T, E, X[:, :1], q))[0] for q in (one, G)]
    print(f"   boundary effect without any correction: rate x {crude[0]:.2f}; compared inside each grain only: x {crude[1]:.2f}")
    report.append((f"hazard ratio, {name}: boundary, no correction / per grain", f"{crude[0]:.2f} / {crude[1]:.2f}", "not given"))
    shape = {}
    for g in np.unique(G):
        a = G == g
        if E[a].sum() > 100:                                                      # small grains are left out
            def nll(q):
                kk, lam = np.exp(q); z = np.maximum(T[a], 1e-9) / lam
                return -(E[a] * (np.log(kk / lam) + (kk - 1) * np.log(z)) - z ** kk).sum()
            shape[int(g)] = round(float(np.exp(minimize(nll, [0.0, np.log(np.median(T[a]))], method="Nelder-Mead").x[0])), 2)
    print("   Weibull shape k per grain (more than 100 events):", shape)
    report.append((f"Weibull shape, {name}", f"{min(shape.values()):.2f} to {max(shape.values()):.2f}", theirs[3]))
    return T, E, X

sH = survival(HH, 0, 38, True, "HH forward", ("0.65 [0.49, 0.88]", "1.62 [1.08, 2.42]", "0.75 [0.71, 0.80]", "1.08 to 1.35"))
sC = survival(CC, 0, 21, True, "CC forward", ("0.51 [0.40, 0.65]", "1.58 [1.28, 1.94]", "0.92 [0.81, 1.04]", "2.52 to 2.88"))
sR = survival(CC, 42, 80, False, "CC return", ("0.69 [0.50, 0.94]", "0.51 [0.39, 0.66]", "0.78 [0.69, 0.87]", "1.11 to 1.75"))
fig, ax = plt.subplots(1, 3, figsize=(13, 3), layout="constrained", sharey=True)
for a, (T, E, X), name in zip(ax, (sH, sC, sR), ("HH forward", "CC forward", "CC return")):
    for flag, col, lab in ((0, "#2a78d6", "farther than 150 nm"), (1, "#eb6834", "near a grain boundary")):
        m = X[:, 0] == flag; tt = np.unique(T[m & E])
        S = np.cumprod([1 - (E[m] & (T[m] == x)).sum() / (T[m] >= x).sum() for x in tt])           # Kaplan-Meier
        a.step(np.r_[0, tt] / 60, np.r_[1, S], where="post", color=col, lw=2, label=lab)
    a.set(title=name, xlabel="time (min)", ylim=(0, 1)); a.legend(frameon=False, fontsize=8); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("share not yet switched"); plt.show()

# %% [markdown]
# **How firm is the boundary effect?** The curves above compare all pixels, without any correction.
#
# - **CC forward:** the slower switching near boundaries is visible directly, with or without correction (rate x 0.38 without, 0.33 with).
# - **HH forward and CC return:** without correction there is no slowdown (x 0.99 and x 1.22). It appears only when pixels of the same grain *and* the same distance from the first wall are compared (x 0.64 and x 0.61). The reason is that pixels near a boundary are
#   also closer to a wall at the start (median 100 against 300 nm in HH), which makes them switch earlier. So for these two branches the result depends on the correction for distance being right.
#
# ### How firm are the numbers of the return sweep?
#
# Four of the frames between -4.5 and -7 V (51, 52, 54, 56) have an interpolated background, and the red share jumps up and down around them. A pixel that flips for one frame counts as switched above. So we repeat the return analysis with frames 51 to 56 left out.

# %%
CC2 = Series("CC"); CC2.red = follow(CC.R, skip=range(51, 57)); f2 = CC2.share(CC2.red)
A2, B2, L2, N2 = wall_motion(CC2, CC2.red, range(42, 80), False)
print(f"Red share at -9.5 V and at the end: {f2[61]:.2f} and {f2[80]:.2f} (all frames: {fC[61]:.2f} and {fC[80]:.2f})")
print(f"New domains on the return: {N2.sum() / A2.sum():.0%} of the switched area (all frames: {Nr.sum() / Ar.sum():.0%})")
report.append(("new domains, CC return without frames 51 to 56", f"{N2.sum() / A2.sum():.0%}", "not given"))
survival(CC2, 42, 80, False, "CC return without frames 51 to 56", ("not given",) * 4);

# %% [markdown]
# The red share at -9.5 V and at the end does not change. The share of new domains drops from 16 % to 6 %, and the slowdown near grain boundaries is no longer clear: its interval now includes 1. **So the details of the return sweep depend on how the background of these frames is treated.**
#
# ## 8. Bursts, and wall speed along and across the lamellae
#
# **Patch sizes.** All pixels that switch in one frame step form connected patches. If events of all sizes occur, the sizes follow a power law $P(S\ge s)\propto s^{-(\tau-1)}$. The most likely exponent for patches of at least $s_0=4$ pixels is
#
# $$\tau=1+\frac{N}{\sum_i\ln\big[s_i/(s_0-\tfrac12)\big]}$$
#
# The typical size is weighted by area, $\sum s^2/\sum s$: the size of the patch that a switched pixel belongs to.
#
# **Direction.** Each newly switched pixel is given to the nearest wall pixel. The number of pixels times the pixel size is the advance of the wall there. $\phi$ is the angle between the direction of motion and the normal of the lamellae.
# The anisotropy is the mean advance for $\phi>60^\circ$ (along the lamellae) over that for $\phi<30^\circ$ (across them). The same number for jitter serves as a control.

# %%
def patches(s, steps, driven):
    size = []
    for k in steps:
        lab, n = ndi.label((s.red[k] == driven) & (s.red[k + 1] != driven) & s.ok, EIGHT)
        size.append(np.bincount(lab.ravel())[1:])
    S = np.concatenate(size).astype(float); big = S[S >= 4]
    return 1 + len(big) / np.log(big / 3.5).sum(), (S ** 2).sum() / S.sum() * s.um2, S.max() * s.um2, S

def anisotropy(s, steps, driven, red=None):
    rows = []; red = s.red if red is None else red
    for k in steps:
        a = red[k] == driven; new = a & (red[k + 1] != driven) & s.ok
        wall = a & ndi.binary_dilation(~a) & s.ok
        dist, (iy, ix) = ndi.distance_transform_edt(~wall, return_indices=True)
        lab, n = ndi.label(new, EIGHT)
        if n:
            far = np.flatnonzero(ndi.minimum(dist, lab, np.arange(1, n + 1)) > 6) + 1
            new &= ~np.isin(lab, far)
        count = np.zeros(a.shape); np.add.at(count, (iy[new], ix[new]), 1)
        sm = ndi.gaussian_filter(a.astype(float), 1.5); gy, gx = ndi.sobel(sm, 0), ndi.sobel(sm, 1)
        use = wall & (s.strength > CUT) & (np.hypot(gx, gy) > 1e-3)
        phi = np.degrees(np.arccos(np.clip(np.abs(np.cos(np.arctan2(gy, gx) - (s.stripe + np.pi / 2))), 0, 1)))[use]
        n_ = count[use]; rows.append((n_[phi >= 60].sum(), (phi >= 60).sum(), n_[phi <= 30].sum(), (phi <= 30).sum()))
    r = np.array(rows, float); ratio = lambda r: (r[:, 0].sum() / r[:, 1].sum()) / (r[:, 2].sum() / r[:, 3].sum())
    rng = np.random.default_rng(0); boot = [ratio(r[rng.integers(0, len(r), len(r))]) for _ in range(500)]
    return ratio(r), *np.percentile(boot, [2.5, 97.5])

# check of the method: let red shrink artificially at the same speed in all directions, and twice as fast along the lamellae
yy, xx = np.mgrid[:256, :256]
for speed in (1, 2):
    rng, maps_ = np.random.default_rng(0), [CC.red[0]]
    for _ in range(12):
        dist, (iy, ix) = ndi.distance_transform_edt(maps_[-1], return_indices=True)
        reach = 1.6 * (1 + (speed - 1) * np.cos(np.arctan2(yy - iy, xx - ix) - CC.stripe) ** 2)
        maps_.append(maps_[-1] & ~(rng.random(dist.shape) < reach - dist + 0.5))
    print(f"artificial growth, {speed} x as fast along the lamellae: the method finds {anisotropy(CC, range(12), True, np.array(maps_))[0]:.2f}")

branches = (("HH forward", HH, range(38), True, ("1.98", "0.038", "1.87 [1.70, 2.04]", "1.18")), ("CC forward", CC, range(21), True, ("1.68", "0.096", "1.08 [0.83, 1.57]", "0.94")), ("CC return", CC, range(42, 61), False, ("1.77", "0.47", "2.28 [1.71, 3.75]", "2.37")))
fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
for (name, s, st, drv, th), col in zip(branches, ("#1a1a19", "#eb6834", "#2a78d6")):
    tau, size, largest, S = patches(s, st, drv); an, jit = anisotropy(s, st, drv), anisotropy(s, st, not drv)
    print(f"{name}: exponent {tau:.2f}, typical patch {size:.3f} um^2, largest {largest:.2f} um^2;  wall advance along / across the lamellae {an[0]:.2f} [{an[1]:.2f}, {an[2]:.2f}], jitter {jit[0]:.2f}")
    report += [(f"patch sizes, {name}: exponent / typical size (um^2)", f"{tau:.2f} / {size:.3f}", f"{th[0]} / {th[1]}"), (f"advance along / across lamellae, {name} (jitter)", f"{an[0]:.2f} [{an[1]:.2f}, {an[2]:.2f}] ({jit[0]:.2f})", f"{th[2]} ({th[3]})")]
    q = np.sort(S) * s.um2; ax.loglog(q, 1 - np.arange(len(q)) / len(q), color=col, lw=2, label=name)
ax.set(xlabel="patch area (um$^2$)", ylabel="share of patches at least this large"); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False); plt.show()

# %% [markdown]
# ## 9. Pixel model: where does switching happen?
#
# **Derivation.** A wall pixel switches when it gets over a barrier $U$. The rate is $r=r_0e^{-U}$ ($U$ in units of the thermal energy). The probability to switch within one frame of length $\Delta t$ is $p=1-e^{-r\Delta t}$, and for small steps the
# odds are $p/(1-p)\approx r\Delta t$. Suppose that bias, neighbours, grain boundaries and so on each change the barrier by an amount proportional to a feature $x_j$. Then the logarithm of the odds is a straight sum:
#
# $$\ln\frac{p}{1-p}=\beta_0+\sum_j\beta_jx_j\quad\Longleftrightarrow\quad p=\frac{1}{1+e^{-(\beta_0+\sum_j\beta_jx_j)}}$$
#
# This is logistic regression. The weights maximize the likelihood $\prod p^{\,y}(1-p)^{1-y}$, where $y=1$ for pixels that did switch. It is the hazard model of section 7 in steps of one frame.
#
# **Which pixels.** Forward switching is wall motion, so only pixels within 2 pixels of a wall may switch. A second model of the same form describes jitter (blue back to red).
#
# **Features.** Switched neighbours in 3 x 3 and 7 x 7 windows; the bias, its step, its distance to the largest bias so far, and bends at 2, 4, 6, 8, 10 V; how long the wall has been there; how often this bias was reached before; closeness to a grain boundary,
# $e^{-d/150\,{\rm nm}}$; clearness of the lamellae and how parallel the wall is to them; the bias relative to the grain bias $V_g$; an offset for the CC area.
#
# **Test.** The model is trained on the early frames (HH up to 26, CC up to 12). Then it starts from the first measured map and runs through the whole bias path on its own output ("roll-out"). The score is the overlap of the switched regions,
# $\mathrm{IoU}=|S_{\rm model}\cap S_{\rm data}|/|S_{\rm model}\cup S_{\rm data}|$. This is a split in time within the same two areas, not a test on a new area.

# %%
def logistic(X, y, w=None, C=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z, w = np.c_[(X - mu) / sd, np.ones(len(X))], np.ones(len(X)) if w is None else w
    def cost(b):
        z = Z @ b; g = Z.T @ (w * (1 / (1 + np.exp(-z)) - y)); g[:-1] += b[:-1] / C
        return (w * (np.logaddexp(0, z) - y * z)).sum() + 0.5 * (b[:-1] ** 2).sum() / C, g
    b = minimize(cost, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=3000)).x
    return (lambda Q: 1 / (1 + np.exp(-(np.c_[(Q - mu) / sd, np.ones(len(Q))] @ b)))), b

def auc(score, y):
    r = np.empty(len(score)); o = np.argsort(score, kind="stable"); r[o] = np.arange(1, len(score) + 1)
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())

def candidates(s, red, state):
    m = (red == state) & s.ok
    return m & (ndi.distance_transform_edt(red == state) <= 2)

def features(s, red, k, dwell, at, Vg, area):
    blue = (~red).astype(float); V_, Vn = s.V[:k + 1], s.V[k + 1]; top = V_.max()
    sm = ndi.gaussian_filter(red.astype(float), 1.5); gy, gx = ndi.sobel(sm, 0), ndi.sobel(sm, 1)
    along = np.abs(np.sin(np.arctan2(gy, gx) - s.stripe)) * s.strength                                   # 1 = wall parallel to the lamellae
    one = np.ones(at.sum())
    cols = [ndi.uniform_filter(blue, 3)[at], ndi.uniform_filter(blue, 7)[at], np.log1p(dwell[at]), np.exp(-np.minimum(s.d_gb[at], 1000) / 150), along[at], s.strength[at]]
    cols += [x * one for x in [Vn, Vn - V_[-1], Vn - top, float(Vn < top), max(0, Vn - top + 1), np.log1p((V_ >= Vn - 0.25).sum())] + [max(0, Vn - q) for q in (2, 4, 6, 8, 10)]]
    vg, share = (np.zeros(s.ok.shape) for _ in range(2))
    for g, (v, f) in Vg.items(): vg[s.grain == g], share[s.grain == g] = v, f
    return np.stack(cols + [Vn - vg[at], np.maximum(0, Vn - vg[at]), share[at], area * one, area * Vn * one], 1)

def collect(s, steps, Vg, area, state):
    X, y, dwell = [], [], np.zeros(s.ok.shape)
    for k in range(max(steps) + 1):
        near = candidates(s, s.red[k], True) | candidates(s, s.red[k], False); dwell = np.where(near, dwell + 1, 0)
        if k in steps:
            at = candidates(s, s.red[k], state); X.append(features(s, s.red[k], k, dwell, at, Vg, area)); y.append((s.red[k + 1] != state)[at])
    return np.concatenate(X), np.concatenate(y)

def rollout(s, last, Vg, area, models, seed):
    rng, red, dwell, out = np.random.default_rng(seed), s.red[0].copy(), np.zeros(s.ok.shape), [s.red[0]]
    for k in range(last):
        near = candidates(s, red, True) | candidates(s, red, False); dwell = np.where(near, dwell + 1, 0); new = red.copy()
        for state, f in models.items():
            at = candidates(s, red, state); flip = rng.random(at.sum()) < f(features(s, red, k, dwell, at, Vg, area)); new[at] = np.where(flip, not state, state)
        red = new; out.append(red)
    return np.array(out)

models = {}
for state in (True, False):
    (Xh, yh), (Xc, yc) = collect(HH, range(26), VgH, 0, state), collect(CC, range(12), VgC, 1, state)
    Xh, yh, Xc, yc = Xh[::4], yh[::4], Xc[::4], yc[::4]; n = len(yh) + len(yc)
    models[state], _ = logistic(np.r_[Xh, Xc], np.r_[yh, yc].astype(float), np.r_[np.full(len(yh), n / 2 / len(yh)), np.full(len(yc), n / 2 / len(yc))])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained"); maps = {}
for a, (name, s, Vg, area, last, tr, th) in zip(ax, (("HH", HH, VgH, 0, 38, 26, ("0.78", "0.42", "0.05", "0.14")), ("CC", CC, VgC, 1, 21, 12, ("0.75", "0.34", "0.10", "0.25")))):
    X, y = collect(s, range(tr, last), Vg, area, True); score = auc(models[True](X), y)
    runs = [rollout(s, last, Vg, area, models, seed) for seed in range(3)]; maps[name] = runs[0]; f = s.share(s.red[:last + 1])
    iou = np.mean([[(a_ & b_).sum() / max(1, (a_ | b_).sum()) for a_, b_ in ((s.red[0] & ~r[k] & s.ok, s.red[0] & ~s.red[k] & s.ok) for k in range(1, last + 1))] for r in runs])
    err = np.mean([np.abs(s.share(r) - f)[1:].mean() for r in runs]); none = np.abs(f - f[0])[1:].mean()
    print(f"{name}: next-frame score (AUC) on later frames {score:.2f};  roll-out: overlap {iou:.2f}, error of the red share {err:.3f} (no change at all: {none:.3f})")
    report += [(f"pixel model, {name}: next-frame AUC", f"{score:.2f}", th[0]), (f"pixel model, {name}: roll-out overlap", f"{iou:.2f}", th[1]), (f"pixel model, {name}: error of the red share (no change)", f"{err:.2f} ({none:.2f})", f"{th[2]} ({th[3]})")]
    a.plot(f, color="#1a1a19", lw=2, label="measured")
    for i, r in enumerate(runs): a.plot(s.share(r), color="#2a78d6", lw=1.2, label="pixel model, three runs" if i == 0 else None)
    a.axvline(tr, color="#b5b3aa", lw=1); a.set(title=f"{name} (trained left of the line)", xlabel="frame", ylabel="red share", ylim=(0, None)); a.legend(frameon=False, fontsize=8); a.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# ### Time frames: how the pixel model moves a wall
#
# The model does not move a wall as a line. It repeats one small step for every frame:
#
# 1. **Find the wall.** Take the present map and mark the red pixels within 2 pixels of a blue one. Only these may switch.
# 2. **Give each of them a probability.** The equation above turns neighbours, bias, grain, lamellae and wall age into $p$.
# 3. **Draw.** Each marked pixel switches with its probability $p$. The new edge of the red area is the new wall.
# 4. **Repeat** with the next bias, starting from this new map.
#
# So the motion of a wall is the sum of many single pixels that switch beside it, and the domains change shape because $p$ differs from place to place.
#
# **One step, close up** (CC, 1.5 um wide). Black line: wall. Yellow: pixels that switch in the next step. Top: the measured map. Middle: the probability that the model gives to the marked pixels of the same measured map. Bottom: the model on its own,
# started from the first measured map; from then on it only sees its own maps and the bias.

# %%
def scene(ax, s, red, new=None, win=None, bounds=True):
    """Domain map on the shaded topography; `new` marks pixels in yellow, the black line is the domain wall."""
    grey = 0.45 + 0.75 * data[f"{'HH' if s is HH else 'CC'}_relief"][..., None] / 255.0
    rgb = np.where(red[..., None], (0.90, 0.47, 0.44), (0.53, 0.71, 0.94))
    if new is not None: rgb = np.where(new[..., None], (1.0, 0.83, 0.23), rgb)
    um, n = s.px / 1000, len(red); x = (np.arange(n) + 0.5) * um
    ax.imshow(np.clip(rgb * grey, 0, 1), origin="lower", extent=(0, n * um, 0, n * um), interpolation="nearest")
    ax.contour(x, x, red, levels=[0.5], colors="k", linewidths=0.5 if win is None else 1.2)
    if bounds: ax.contour(x, x, s.grain, levels=np.arange(1.5, s.grain.max()), colors="w", linewidths=1.2)
    ax.set(xticks=[], yticks=[])
    if win: ax.set(xlim=win[:2], ylim=win[2:])

fig, ax = plt.subplots(3, 5, figsize=(13, 8.2), layout="constrained")
dwell, show, win = np.zeros(CC.ok.shape), (2, 4, 6, 8, 10), (1.45, 2.95, 2.3, 3.8)          # window in um
for k in range(max(show) + 1):
    near = candidates(CC, CC.red[k], True) | candidates(CC, CC.red[k], False); dwell = np.where(near, dwell + 1, 0)
    if k not in show: continue
    j = show.index(k); at = candidates(CC, CC.red[k], True); p = np.full(CC.ok.shape, np.nan); p[at] = models[True](features(CC, CC.red[k], k, dwell, at, VgC, 1))
    scene(ax[0, j], CC, CC.red[k], CC.red[k] & ~CC.red[k + 1], win); scene(ax[1, j], CC, CC.red[k], None, win); scene(ax[2, j], CC, maps["CC"][k], maps["CC"][k] & ~maps["CC"][k + 1], win)
    n = len(p) * CC.px / 1000; im = ax[1, j].imshow(p, origin="lower", extent=(0, n, 0, n), cmap="magma", vmin=0, vmax=0.8, interpolation="nearest"); ax[1, j].set(xlim=win[:2], ylim=win[2:])
    ax[0, j].set_title(f"frame {k}, {CC.V[k]:+.1f} V, next {CC.V[k + 1]:+.1f} V", fontsize=10)
for a, t in zip(ax[:, 0], ("measured map", "model: probability p", "model on its own output")): a.set_ylabel(t, fontsize=11)
fig.colorbar(im, ax=ax, shrink=0.35, label="switching probability p")
plt.show()

# %% [markdown]
# - **What the model captures:** switching sits at the walls, $p$ rises with the bias, and it is higher at the tips of the red lamellae than on their long sides, as in the data.
# - **What it misses:** the measured wall runs ahead along single lamellae, often by more than 2 pixels in one step. The model cannot do that, so its wall stays smoother and slower.
#
# **The whole movie.** Both areas on the topography, measured above and model below. White: grain boundaries. Yellow: switched since the frame to the left. The model was trained on HH up to frame 26 and on CC up to frame 12; the frames marked "test" are later.

# %%
fig, ax = plt.subplots(4, 6, figsize=(13, 9.3), layout="constrained")
for r, (name, s, show, tr) in enumerate((("HH", HH, (0, 8, 16, 22, 30, 38), 26), ("CC", CC, (0, 6, 9, 12, 15, 21), 12))):
    for j, k in enumerate(show):
        for i, (lab, red) in enumerate((("measured", s.red), ("pixel model", maps[name]))):
            a = ax[2 * r + i, j]; scene(a, s, red[k], red[show[j - 1]] & ~red[k] if j else None)
            if j == 0: a.set_ylabel(f"{name}, {lab}", fontsize=11)
        ax[2 * r, j].set_title(f"frame {k}, {s.V[k]:+.1f} V" + (", test" if k > tr else ""), fontsize=10)
plt.show()

# %%
for name, s, last in (("HH", HH, 38), ("CC", CC, 21)):
    near = total = 0
    for k in range(last):
        sw = s.red[k] & ~s.red[k + 1] & s.ok; total += sw.sum(); near += (sw & (ndi.distance_transform_edt(s.red[k]) <= 2)).sum()
    step = [(lambda A, B, L, N: 1000 * np.median(A / L))(*wall_motion(s, red, range(last), True)) for red in (s.red, maps[name])]
    print(f"{name}: {near / total:.0%} of the measured switching lies within 2 pixels of the wall; median wall step {step[0]:.0f} nm per frame measured, {step[1]:.0f} nm in the model")

# %% [markdown]
# **The first-switch map again, now also for the model.** This is panel (c, d) of the microstructure figure, computed here from our own maps, beside the same map for the pixel model.

# %%
def first_bias(s, red, last):
    k = first_change(red, 0, last, False); return np.where(s.red[0] & s.ok & (k > 0), s.V[k], np.nan), s.red[0] & s.ok & (k == 0)
fig, ax = plt.subplots(1, 4, figsize=(13, 3.4), layout="constrained")
for j, (name, s, last) in enumerate((("HH", HH, 38), ("CC", CC, 21))):
    for i, (lab, red) in enumerate((("measured", s.red), ("pixel model", maps[name]))):
        b, never = first_bias(s, red, last); a = ax[2 * j + i]; a.imshow(np.where(never, 1.0, np.nan), cmap=ListedColormap(["#c2c2c2"]), origin="lower"); im = a.imshow(b, cmap="viridis", vmin=2, vmax=s.V[:last + 1].max(), origin="lower")
        a.contour(s.grain, levels=np.arange(1.5, s.grain.max()), colors="k", linewidths=0.6); a.set(xticks=[], yticks=[]); a.set_title(f"{name}, {lab}", fontsize=11)
    fig.colorbar(im, ax=ax[2 * j:2 * j + 2], shrink=0.85, label="first-switch bias (V)")
    (bm, nm), (bp, np_) = first_bias(s, s.red, last), first_bias(s, maps[name], last); both = np.isfinite(bm) & np.isfinite(bp)
    rk = lambda v: np.argsort(np.argsort(v)); per = {int(g): round(float(np.corrcoef(rk(bm[both & (s.grain == g)]), rk(bp[both & (s.grain == g)]))[0, 1]), 2) for g in np.unique(s.grain[both]) if (both & (s.grain == g)).sum() > 500}
    print(f"{name}: switched in both {both.sum()} pixels; median difference model minus data {np.median(bp[both] - bm[both]):+.1f} V, within 1 V: {(np.abs(bp - bm)[both] <= 1).mean():.0%}; rank correlation inside each grain {per}")
plt.show()

# %% [markdown]
# **How to read it.** In both areas the model starts at the right walls and moves them in the right direction: the bias of the first switch rises with the distance from the wall, as measured.
#
# - **HH:** four fifths of the measured switching lies within 2 pixels of a wall, so the model can follow it. The model wall still advances more slowly (7 against 11 nm per frame) and evenly along its length, where the measured wall sweeps across the middle grain from its left side.
# - **CC:** the measured walls cross the large grain between 4 and 8 V by running along the lamellae, and almost half of the switched pixels lie farther than 2 pixels from the wall of the frame before. The model cannot reach them and leaves a large red area.
#
# This is the reason to add places from the phase-field model where switching may also start (`pixel_plus_phase_field.ipynb`).

# %% [markdown]
# ### Both directions in one model
#
# Forward and return are fitted together. Every weight gets a correction $\delta_j$ that only acts on the return ($r=1$):
#
# $$\ln\frac{p}{1-p}=\beta_0+\gamma r+\sum_j(\beta_j+\delta_jr)\,x_j$$
#
# If the 95 % interval of $\delta_j$ excludes zero, the feature acts differently on the way back. The interval comes from resampling whole frame steps.

# %%
def joint_rows(steps, driven, sign):
    rows, dwell = [], np.zeros(CC.ok.shape)
    for k in steps:
        red_ = CC.red[k]; near = candidates(CC, red_, True) | candidates(CC, red_, False); dwell = np.where(near, dwell + 1, 0); at = candidates(CC, red_, driven)
        sw = (red_ != driven).astype(float); sm = ndi.gaussian_filter(sw, 1.5); gy, gx = ndi.sobel(sm, 0), ndi.sobel(sm, 1)
        along = np.abs(np.sin(np.arctan2(gy, gx) - CC.stripe)) * CC.strength
        X = np.c_[ndi.uniform_filter(sw, 3)[at], ndi.uniform_filter(sw, 7)[at], np.log1p(dwell[at]), np.exp(-np.minimum(CC.d_gb[at], 1000) / 150), (CC.strength > CUT)[at], along[at], np.full(at.sum(), sign * CC.V[k + 1])]
        rows.append((X[::3], (CC.red[k + 1] != driven)[at][::3].astype(float), np.full(len(X[::3]), float(not driven))))
    return rows

rows = joint_rows(range(21), True, 1) + joint_rows(range(42, 61), False, -1)
allX = np.concatenate([r[0] for r in rows]); mu, sd = allX.mean(0), allX.std(0)

def joint_fit(rows):
    X, y, r = (np.concatenate([q[i] for q in rows]) for i in range(3)); Z = (X - mu) / sd
    Q = np.c_[Z, Z * r[:, None], r]; _, b = logistic(Q, y); b = b[:-1] / (Q.std(0) + 1e-9); n = Z.shape[1]
    return b[:n], b[n:2 * n]

names = ("neighbours 3 x 3", "neighbours 7 x 7", "age of the wall", "near a grain boundary", "clear lamellae (stand-in)", "wall along the lamellae", "bias")
beta, delta = joint_fit(rows); rng = np.random.default_rng(0)
boot = np.array([joint_fit([rows[i] for i in np.r_[rng.integers(0, 21, 21), 21 + rng.integers(0, 19, 19)]])[1] for _ in range(40)]); lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
th = {"near a grain boundary": "-0.59 / -0.40", "age of the wall": "-0.72 / -0.27", "clear lamellae (stand-in)": "+0.64 / -0.79", "wall along the lamellae": "-0.38 / -0.15", "neighbours 3 x 3": "+0.41 / +0.50", "neighbours 7 x 7": "+0.31 / +0.02"}
print(f"{'feature':28s} forward  return   correction [95 % interval]")
for j, nm in enumerate(names):
    print(f"{nm:28s} {beta[j]:+.2f}    {beta[j] + delta[j]:+.2f}    {delta[j]:+.2f} [{lo[j]:+.2f}, {hi[j]:+.2f}] {'differs' if lo[j] * hi[j] > 0 else ''}")
    if nm in th: report.append((f"joint model, {nm}: forward / return", f"{beta[j]:+.2f} / {beta[j] + delta[j]:+.2f}", th[nm]))

# %% [markdown]
# ## 10. How this connects to the phase-field model
#
# The phase-field model gives a voltage that switches a lamella (see `phase_field_pzt.ipynb`). It can enter the pixel model as a shift of the grain bias that follows the lamella phase $\phi_{\rm lam}$:
#
# $$V-V_g\ \longrightarrow\ V-V_g-A\cos(\phi_{\rm lam}-\phi_0)$$
#
# with separate amplitudes $A$ for the forward and the return sweep. The phase-field run can also offer places where switching starts away from a wall, which the pixel model cannot invent.
#
# ## 11. Our numbers beside the separate analysis

# %%
print(f"{'quantity':84s} {'this notebook':30s} separate analysis\n" + "-" * 148)
for q, a, b in report: print(f"{q:84s} {a:30s} {b}")
print("* upper value extrapolated, see section 3")
print(f"\nrun time {time.time() - t_start:.0f} s")

# %% [markdown]
# **Same answer with both codes**
#
# - The red share through the forward sweep and at the end of the loop, and the range of the grain bias.
# - Walls move less when the same bias is visited again. Forward switching is wall motion; on the return a larger part is new domains (16 % with all frames, 6 % without the unreliable ones, against 1 % forward).
# - Switching near grain boundaries is slower in the forward sweeps: directly in CC (0.33), and in HH after the correction for grain and wall distance (0.64).
# - For the whole HH area KAI needs $n=0.3$, while single grains give 1.1 to 1.8. The low value comes from mixing grains with different rates.
# - The sizes of switched patches follow a power law with an exponent of 1.7 to 2.0.
# - The pixel model reaches an overlap of 0.41 (HH) and 0.32 (CC). In CC it is too slow late in the sweep.
#
# **Different answer**
#
# - **Return sweep of CC near -9.5 V:** between -4.5 and -7 V several frames have an interpolated background, and the small peak of the curve there is not reliable. At -9.5 V we find a red share of 0.21, the separate analysis 0.32. The KAI numbers of the return differ for the same reason.
# - **Grain boundaries and lamellar areas on the return:** our ratios (0.61 and 1.05) change to 0.80 [0.44, 1.66] and 0.55 [0.30, 1.05] when frames 51 to 56 are left out. We cannot confirm either effect on the return.
# - **Size of the return patches:** 0.05 um$^2$ here, 0.47 um$^2$ in the separate analysis. We do not find larger bursts on the return.
# - **Effect of lamellar areas on the rate:** with our stand-in map we see no clear effect in HH (1.07), where the separate analysis finds 1.62. Its detected twin walls are needed to settle this.
# - **Speed along and across the lamellae:** our values are larger, and in HH the jitter control is almost as large (2.2 against 2.9). We make no claim from this measurement.
#
# **Not repeated here:** detection of twin walls and raised islands, removal of single feature groups, the disorder-to-coupling ratio, the memory of single lamellae, the second cycle (DD), and the creep fit.
