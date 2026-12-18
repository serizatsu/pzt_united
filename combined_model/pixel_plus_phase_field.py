# %% [markdown]
# # Pixel model + phase-field model: one equation for domain switching
#
# This notebook joins the two approaches of the project and compares them with the standard KAI curve.
#
# | Model | Says how much switches | Says where | Built from |
# |---|---|---|---|
# | **Pixel model** | yes | yes | the measured frames only |
# | **Phase-field model** | yes | yes | the energy of PZT |
# | **Pixel + phase-field** | yes | yes | both |
# | **KAI** | yes | **no** | one curve for the whole area |
#
# The two parts are explained in their own notebooks: `experiment_pzt.ipynb` (signal, domain maps, pixel model, KAI) and `phase_field_pzt.ipynb` (energy, evolution equation, switching voltage). Here the phase-field runs are read from the data file.
#
# Two measured sweeps with positive bias are used, where red domains (up) turn blue (down). **CC**: 4 um area, 22 frames. **HH**: another area, 10 um, 39 frames. Source: Zenodo, DOI 10.5281/zenodo.23320090.
# For each area there are five phase-field runs. They differ only in the random crystal orientations of the grains, which were not measured.
#
# **Where the data come from:** the runs were made with the model of `phase_field_pzt.ipynb` (same equations, constants and setup values; the first HH run has 99.5 % of the cells in common with the run shown there). The measured HH maps are those of `experiment_pzt.ipynb`. The CC maps are the second version described there (97 to 99 % of the pixels agree).
#
# **To run it:** keep `combined_data.npz` in the same folder. It needs numpy, scipy and matplotlib and takes about two minutes.
#
# **Colours in all equations and figures:** <span style="color:#B4500F">**orange = pixel model**</span>, <span style="color:#1F5FA8">**blue = phase-field model**</span>, <span style="color:#8E44AD">**purple = both**</span>, gray = KAI.

# %%
import time
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy import ndimage as ndi
from scipy.optimize import least_squares, minimize

t_start = time.time()
data = np.load("combined_data.npz")
ORANGE, BLUE, PURPLE, GRAY, INK = "#B4500F", "#1F5FA8", "#8E44AD", "#6B7A8D", "#14213D"     # pixel, phase-field, pixel + phase-field, KAI, measured
CMAP = ListedColormap(["#86b6ef", "#e5776f"])

class Area:
    """Measured maps (red = not yet switched) and five phase-field runs (True = switched) of one area."""
    def __init__(self, tag, name):
        g = lambda k: data[f"{tag}_{k}"]
        self.name, self.V, self.dt, self.ok, self.train = name, g("V"), g("dt"), g("valid"), int(g("train"))
        ny, nx = self.ok.shape; T = len(self.V); self.T = T
        self.red = np.unpackbits(g("red"))[:T * ny * nx].reshape(T, ny, nx).astype(bool)
        pf = np.unpackbits(g("pf"))[:5 * T * ny * nx // 4].reshape(5, T, ny // 2, nx // 2).astype(bool)
        self.pf = pf.repeat(2, 2).repeat(2, 3)                                                # the simulation cell is two pixels wide
        self.near_gb = np.exp(-np.minimum(ndi.distance_transform_edt(~g("boundary")) * float(g("pixel_nm")), 1000) / 150)
        self.grains = [(g("grains") == i).astype(float) for i in np.unique(g("grains")) if i >= 2]
        self.texture = g("texture").astype(float)
        self.lam = [g("lam_region").astype(float), g("lam_region") * np.cos(g("lam_phase").astype(float)), g("lam_region") * np.sin(g("lam_phase").astype(float))] if tag == "CC" else None
        self.share = np.array([r[self.ok].mean() for r in self.red])                          # red share of the area
        self.test = slice(self.train + 1, T)                                                  # frames not used for training

CC, HH = Area("CC", "CC: 0 to +10.5 V"), Area("HH", "HH: +1 to +11.5 V")
for a in (CC, HH): print(f"{a.name}: {a.T} frames, red share {a.share[0]:.2f} to {a.share[-1]:.2f}; trained on frames 0 to {a.train}, tested on frames {a.train + 1} to {a.T - 1}")

# %% [markdown]
# ## 1. The equations
#
# ### Pixel model
#
# A pixel next to a domain wall switches when it gets over a barrier. If each property of the pixel changes the barrier by its own amount, the logarithm of the odds is a sum (derivation in `experiment_pzt.ipynb`):
#
# $$\ln\frac{p_k(\mathbf x)}{1-p_k(\mathbf x)}=w_0+\mathbf w_n\!\cdot\mathbf n_k(\mathbf x)+\mathbf w_V\!\cdot\mathbf v_k(g)+\mathbf w_h\!\cdot\mathbf h_k(\mathbf x),\qquad \mathbf x\ \text{within 2 pixels of a wall}$$
#
# $p_k$: probability to switch between frames $k$ and $k+1$. $\mathbf n$: share of switched neighbours (3 x 3 and 7 x 7 pixels). $\mathbf v$: the bias and its history, with an own offset and slope for each grain $g$, which plays the role of $V-V_g$.
# $\mathbf h$: age of the wall, closeness to a grain boundary, clearness of the lamella texture. The weights $\mathbf w$ are fitted to the early frames.
#
# ### Phase-field model
#
# The polarization $\mathbf P$ moves downhill in energy (derivation in `phase_field_pzt.ipynb`):
#
# $$\frac{\partial\mathbf P}{\partial t}=-\mathcal L\,\frac{\delta F}{\delta\mathbf P},\qquad F=\int\big(f_{\rm Landau}+f_{\rm gradient}+f_{\rm elastic}+f_{\rm electric}\big)\,dV$$
#
# The tip bias enters through the electric energy. It is started from the first measured map. It gives three things:
#
# $$s^{\rm PF}_k(\mathbf x)=\begin{cases}1&P_3<0\ \text{(switched)}\\0&\text{otherwise}\end{cases}\qquad\quad Q^{\rm PF}_k=\big\langle s^{\rm PF}_k\big\rangle\qquad\quad V_+=V_c+(1-\eta)\frac{f\,P_{3,0}}{C_d}$$
#
# a map of **where** it has switched, **how much** has switched, and a **switching voltage** that depends on the starting polarization $P_{3,0}$ of a lamella.
#
# ### Joining them
#
# **Step 1: where.** Take the pixel model as the first estimate of the odds, and the phase-field map $s$ as new evidence. Bayes' rule multiplies the odds by how much more often $s$ occurs at pixels that switch ($y=1$) than at pixels that do not ($y=0$):
#
# $$\frac{p}{1-p}\;\to\;\frac{p}{1-p}\times\frac{P(s\,|\,y=1)}{P(s\,|\,y=0)}$$
#
# $s$ is either 0 or 1, so the logarithm of the last factor is always a straight line, $a+w_s s$. The evidence therefore enters the sum as **one more term**. This is exact if $s$ and the pixel properties are independent for a given $y$. They are not fully independent, so all weights are fitted together.
#
# **Step 2: how much.** If the phase-field model says that a share $Q$ has switched under this bias history, the rate is multiplied by $e^{w_QQ}$. This is the simplest choice. It also adds one term, with an own weight for each grain.
#
# **Step 3: start sites.** The pixel model lets a pixel switch only next to a wall. In the phase-field model the polarization can also become unstable away from a wall. These places are added to the pixels that may switch.
#
# **Step 4: lamellae.** A switching voltage that follows the lamella phase $\phi$ shifts the bias by $\Delta V_{\rm lam}=A\cos(\phi-\phi_0)$. This adds $a\cos\phi+b\sin\phi$, with two more weights $a$ and $b$.
#
# ### The combined equation
#
# $$\ln\frac{p_k(\mathbf x)}{1-p_k(\mathbf x)}=\underbrace{w_0+\mathbf w_n\!\cdot\mathbf n_k+\mathbf w_V\!\cdot\mathbf v_k(g)+\mathbf w_h\!\cdot\mathbf h_k}_{\text{pixel model}}\;+\;{\color{blue}{\underbrace{w_s\,s^{\rm PF}_{k+1}(\mathbf x)+\bar w_s\,\bar s^{\rm PF}_{k+1}(\mathbf x)+w_{Q,g}\,Q^{\rm PF}_{k+1}}_{\text{phase-field model}}}}$$
#
# $$\mathbf x\in\lbrace\text{within 2 pixels of a wall}\rbrace\;\cup\;{\color{blue}{\underbrace{\lbrace s^{\rm PF}_{k+1}(\mathbf x)=1\rbrace}_{\text{start sites from the phase-field model}}}}$$
#
# | Part | Comes from | Question it answers |
# |---|---|---|
# | $\mathbf w_n\cdot\mathbf n$, $\mathbf w_V\cdot\mathbf v$, $\mathbf w_h\cdot\mathbf h$ | pixel model | does the wall move here, at this bias? |
# | <span style="color:#1F5FA8">$w_s\,s^{\rm PF}$, $\bar w_s\,\bar s^{\rm PF}$ ($\bar s$: mean over 7 x 7 pixels)</span> | <span style="color:#1F5FA8">**phase field**</span> | has the simulation switched at this place? |
# | <span style="color:#1F5FA8">$w_{Q,g}\,Q^{\rm PF}$</span> | <span style="color:#1F5FA8">**phase field**</span> | how far is the simulation as a whole? |
# | <span style="color:#1F5FA8">$\lbrace s^{\rm PF}=1\rbrace$</span> | <span style="color:#1F5FA8">**phase field**</span> | where can switching start without a wall? |
# | <span style="color:#1F5FA8">$\Delta V_{\rm lam}$</span> | <span style="color:#1F5FA8">**phase field** (voltage equation)</span> | which lamella switches first? Tested alone in section 4, not part of the main comparison. |
#
# ### KAI
#
# $$P_k=P_{\max}\Big\{1-\exp\Big[-\Big(\sum_{j\le k}\frac{\Delta t_j}{\tau_\infty e^{\alpha/V_j}}\Big)^{n}\Big]\Big\}$$
#
# One number per frame for the whole area. $\mathbf x$ does not appear, so KAI cannot say where.
#
# ### The test
#
# All models are fitted to the early frames (CC up to frame 12, HH up to 26). The pixel and the combined model then start from the first measured map and run through the whole bias path on their own output. Scores are taken on the later frames.
#
# - **How much:** mean error of the red share of the area.
# - **Where:** overlap of the switched areas, (common area) / (area switched in either of the two).
# - **Where, at the given amount (placement):** a model that switches more area gets a higher overlap by luck alone. So we also compare the common area $c$ with two limits for the same amounts. With $m$ and $d$ the switched shares of the red area in model and data, places that do not depend on each other give $c=md$, and the best possible map gives $c=\min(m,d)$:
#
# $$\text{placement}=\frac{c-md}{\min(m,d)-md}\qquad\text{0 = no better than the amounts alone, 1 = best possible map for this amount}$$
#
# We added this score after seeing the first results, when we noticed that the overlap grows with the amount.

# %%
def logistic(X, y):
    """Weights that maximize the likelihood of the observed switching events (with a weak penalty on large weights)."""
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    def cost(w):
        z = Z @ w; g = Z.T @ (1 / (1 + np.exp(-z)) - y); g[:-1] += w[:-1]
        return (np.logaddexp(0, z) - y * z).sum() + 0.5 * (w[:-1] ** 2).sum(), g
    return mu, sd, minimize(cost, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options=dict(maxiter=4000)).x

def step_features(a, red, age, k, pf, parts, front=2):
    """Pixels that may switch in the step k -> k + 1, the pixel-model features, and the features from the phase-field run."""
    blue = ~red & a.ok; may = red & a.ok & (ndi.distance_transform_edt(~blue) <= front)
    if "sites" in parts: may |= red & a.ok & pf[k + 1]                                        # PHASE FIELD: start sites away from a wall
    V_, Vn = a.V[:k + 1], a.V[k + 1]; n = may.sum(); one = np.ones(n); b = blue.astype(float); G = [g[may] for g in a.grains]
    X = [ndi.uniform_filter(b, 3)[may], ndi.uniform_filter(b, 7)[may], np.log1p(age[may]), a.near_gb[may], a.texture[may]] + G
    X += [x * one for x in [Vn, Vn - V_[-1], Vn - V_.max(), float(Vn < V_.max()), max(0.0, Vn - V_.max() + 1), np.log1p((V_ >= Vn - 0.25).sum())] + [max(0.0, Vn - c) for c in (2, 4, 6, 8, 10)]] + [g * Vn for g in G]
    S = []
    if "voltage" in parts: S += [c[may] for c in a.lam]                                       # PHASE FIELD: switching voltage that follows the lamellae
    if "where" in parts: s = pf[k + 1].astype(float); S += [s[may], ndi.uniform_filter(s, 7)[may]]      # PHASE FIELD: has this place switched?
    if "amount" in parts: Q = pf[k + 1][a.ok].mean(); S += [Q * one] + [g * Q for g in G]     # PHASE FIELD: how much has switched?
    return may, np.stack(X, 1), np.stack(S, 1) if S else np.zeros((n, 0))

def train(a, pf=None, parts=(), front=2):
    X, y, age = [], [], np.zeros(a.ok.shape)
    for k in range(a.train):
        may, P, S = step_features(a, a.red[k], age, k, pf, parts, front)
        X.append(np.c_[P, S][::4]); y.append((~a.red[k + 1])[may][::4].astype(float)); age = np.where(may, age + 1, 0)
    return logistic(np.concatenate(X), np.concatenate(y))

def run(a, model, pf=None, parts=(), front=2, seed=0):
    """Start from the first measured map and follow the bias path; the model only sees its own maps."""
    mu, sd, w = model; rng = np.random.default_rng(seed); red = a.red[0].copy(); age = np.zeros(a.ok.shape); maps = [red]
    for k in range(a.T - 1):
        may, P, S = step_features(a, red, age, k, pf, parts, front)
        p = 1 / (1 + np.exp(-(((np.c_[P, S] - mu) / sd) @ w[:-1] + w[-1])))
        new = red.copy(); new[may] &= rng.random(may.sum()) >= p; age = np.where(may, age + 1, 0); red = new; maps.append(red)
    return np.array(maps)

def overlap(a, switched):
    """Overlap of the switched regions in every frame: common area / area switched in either of the two."""
    out = [np.nan]
    for k in range(1, a.T):
        m, d = a.red[0] & switched[k] & a.ok, a.red[0] & ~a.red[k] & a.ok; out.append((m & d).sum() / max(1, (m | d).sum()))
    return np.array(out)

def placement(a, switched):
    """Quality of the places at the given amount: 0 = no better than the two amounts alone, 1 = best possible map with this amount."""
    R, out = a.red[0] & a.ok, [np.nan]
    for k in range(1, a.T):
        m, d = switched[k][R], ~a.red[k][R]; chance = m.mean() * d.mean(); out.append(((m & d).mean() - chance) / max(min(m.mean(), d.mean()) - chance, 1e-9))
    return np.array(out)

def score(a, pf=None, parts=(), front=2):
    """Train once, run three times with different random numbers: mean red share and mean overlap per frame, and the maps of the first run."""
    model = train(a, pf, parts, front); runs = [run(a, model, pf, parts, front, s) for s in range(3)]
    return dict(share=np.mean([[m[a.ok].mean() for m in r] for r in runs], 0), where=np.mean([overlap(a, ~r) for r in runs], 0), maps=runs[0], model=model)

def kai_curve(a, n=None):
    """KAI with stepped bias and a largest switchable share, fitted to the training frames only (or to the first n frames)."""
    P, n = 1 - a.share / a.share[0], n or a.train + 1
    f = lambda q: q[3] * (1 - np.exp(-np.cumsum(np.where(a.V > 0, a.dt / np.exp(np.clip(q[0] + q[1] / np.maximum(a.V, 1e-9), -50, 50)), 0)) ** q[2]))
    fits = [least_squares(lambda q: (f(q) - P)[:n], [lt, al, 1.0, 0.8], bounds=([0, 1, 0.3, 0.05], [40, 200, 6, 1])) for lt in (2, 6, 10, 14) for al in (5, 20, 60)]
    return a.share[0] * (1 - f(min(fits, key=lambda r: r.cost).x))

def at_random(a, share):
    """Chance level: the KAI amount, switched at random places."""
    idx = np.flatnonzero((a.red[0] & a.ok).ravel()); order = idx[np.argsort(np.random.default_rng(0).random(len(idx)))]; maps = np.zeros((a.T, a.ok.size), bool)
    for k in range(a.T): maps[k, order[:int(np.clip(round((share[0] - share[k]) * a.ok.sum()), 0, len(idx)))]] = True
    return overlap(a, maps.reshape(a.T, *a.ok.shape))

FULL = ("where", "amount", "sites"); results = {}
for tag, a in (("CC", CC), ("HH", HH)):
    r = results[tag] = dict(pixel=[score(a)], both=[score(a, pf, FULL) for pf in a.pf], kai=kai_curve(a))
    r["phase"] = [dict(share=np.array([1 - m[a.ok].mean() for m in pf]), where=overlap(a, pf), maps=~pf & a.red[0]) for pf in a.pf]
    r["chance"] = at_random(a, r["kai"])
error = lambda a, s: float(np.abs(s - a.share)[a.test].mean()); place = lambda a, w: float(w[a.test].mean())
def spread(v, f): v = sorted(v); return f.format(np.median(v)) + (f" ({f.format(v[0])} to {f.format(v[-1])})" if len(v) > 1 else "")
print("Frames not used for training. Median over five phase-field runs (smallest to largest).\n")
for tag, a in (("CC", CC), ("HH", HH)):
    r = results[tag]; print(f"{a.name:26s} how much: error of the red share     where: overlap          where: placement")
    for lab, key in (("pixel model", "pixel"), ("phase-field model", "phase"), ("pixel + phase-field", "both")):
        print(f"   {lab:23s} {spread([error(a, q['share']) for q in r[key]], '{:.3f}'):34s} {spread([place(a, q['where']) for q in r[key]], '{:.2f}'):24s} {spread([place(a, placement(a, ~q['maps'])) for q in r[key]], '{:.2f}')}")
    print(f"   {'KAI':23s} {error(a, r['kai']):.3f}                              none (KAI has no map)")
    print(f"   for comparison: {np.abs(a.share[a.test] - a.share[a.train]).mean():.3f} if nothing changes after the training; {error(a, kai_curve(a, a.T)):.3f} for KAI fitted to all frames\n")
print(f"time so far {time.time() - t_start:.0f} s")

# %% [markdown]
# ## 2. How much switches: comparison with KAI
#
# Lines are the median, bands the range over the five phase-field runs.

# %%
def lines(ax, x, curves, color, label, lw=2.2, ls="-"):
    c = np.array(curves)
    if len(c) > 1: ax.fill_between(x, c.min(0), c.max(0), color=color, alpha=0.16, lw=0)
    ax.plot(x, np.median(c, 0), color=color, lw=lw, ls=ls, label=label)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
for a_, (tag, a) in zip(ax, (("CC", CC), ("HH", HH))):
    r, x = results[tag], np.arange(a.T); P = lambda s: 1 - np.array(s) / a.share[0]
    a_.axvspan(a.train + 0.5, a.T - 0.5, color="#FDF3E1", lw=0); a_.text(a.train + 0.8, 0.03, "not used\nfor training", color="#8A6D2F", fontsize=9)
    lines(a_, x, [P(q["share"]) for q in r["pixel"]], ORANGE, "pixel model"); lines(a_, x, [P(q["share"]) for q in r["phase"]], BLUE, "phase-field model", 2, "-.")
    lines(a_, x, [P(q["share"]) for q in r["both"]], PURPLE, "pixel + phase-field", 3); lines(a_, x, [P(r["kai"])], GRAY, "KAI", 2, "--")
    a_.plot(x, P(a.share), "o", color=INK, ms=4.5, label="measured"); a_.set(title=a.name, xlabel="frame", ylabel="switched share of the red area", ylim=(-0.02, 1)); a_.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, loc="upper left"); plt.show()

# %% [markdown]
# **CC:** KAI follows the frames it was fitted to and then overshoots (error 0.051). The pixel model is too slow (0.066). The phase-field model starts too early but ends close (0.032), and the combination has about the same error on the later frames as the phase-field model alone (0.035) but also follows the early ones.
#
# **HH:** KAI is clearly the best here (0.004). The combination switches too much (0.086), and adding the phase field makes "how much" worse than the pixel model alone (0.026). Little happens in the test frames: assuming that nothing changes any more gives 0.014.
#
# ## 3. Where it switches: what KAI cannot say

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), layout="constrained")
for a_, (tag, a) in zip(ax, (("CC", CC), ("HH", HH))):
    r, x = results[tag], np.arange(1, a.T); a_.axvspan(a.train + 0.5, a.T - 0.5, color="#FDF3E1", lw=0)
    for key, col, lab, lw, ls in (("pixel", ORANGE, "pixel model", 2.2, "-"), ("phase", BLUE, "phase-field model", 2, "-."), ("both", PURPLE, "pixel + phase-field", 3, "-")): lines(a_, x, [q["where"][1:] for q in r[key]], col, lab, lw, ls)
    a_.set(title=a.name, xlabel="frame", ylabel="overlap with the measured switched area", ylim=(0, 1)); a_.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, loc="upper left", fontsize=9); plt.show()

def maps_figure(a, r, frames):
    rows = (("measured", a.red), ("pixel model", r["pixel"][0]["maps"]), ("phase-field model", r["phase"][0]["maps"]), ("pixel + phase-field", r["both"][0]["maps"]))
    fig, ax = plt.subplots(5, len(frames), figsize=(2.35 * len(frames), 11.9), layout="constrained")
    for j, k in enumerate(frames):
        for i, (lab, m) in enumerate(rows):
            ax[i, j].imshow(m[k], cmap=CMAP, origin="lower"); ax[i, j].set_title(f"frame {k}, {a.V[k]:+.1f} V" if i == 0 else f"overlap {overlap(a, ~m)[k]:.2f}", fontsize=10); ax[i, 0].set_ylabel(lab, fontsize=11)
        s = 1 - r["kai"][k] / a.share[0]; ax[4, j].imshow(np.full((2, 2), 0.5), cmap="Greys", vmin=0, vmax=3); ax[4, j].text(0.5, 0.5, f"{s:.0%} switched\nno map", ha="center", va="center", fontsize=12); ax[4, 0].set_ylabel("KAI", fontsize=11)
    for q in ax.ravel(): q.set(xticks=[], yticks=[])
    plt.show()

maps_figure(CC, results["CC"], (9, 13, 15, 18, 21))

# %% [markdown]
# The figure shows the first of the five runs.
#
# **CC:** the combination has the largest overlap (0.80, pixel model 0.66). Most of this gain comes from the better amount: the placement score rises only from 0.63 to 0.68.
#
# **HH:** here the places themselves get better: placement rises from 0.19 to 0.67. But too much switches.
#
# The phase-field model alone places the switched area hardly better than its amount alone would in CC (0.07), and a little better in HH (0.28). KAI gives one number per frame and no map.
#
# ## 4. Which part of the phase field does the work?
#
# Here the phase-field parts are switched on one at a time. The controls contain no correct phase-field map. One uses start sites from a map turned by 180 degrees. The others have no phase field at all, but a wider zone ("front") around the walls in which pixels may switch: 3 or 4 pixels instead of 2.

# %%
def away_from_walls(a, maps):
    """Share of the switched area that did not start within 2 pixels of a wall."""
    new = far = 0
    for k in range(1, a.T):
        n = maps[k - 1] & ~maps[k] & a.ok; new += n.sum(); far += (n & (ndi.distance_transform_edt(maps[k - 1] | ~a.ok) > 2)).sum()
    return far / new

tests = [("pixel model", (), "own", 2), ("+ lamella voltage", ("voltage",), "own", 2), ("+ where (state)", ("where",), "own", 2), ("+ how much (amount)", ("amount",), "own", 2), ("+ start sites", ("sites",), "own", 2),
         ("+ where, how much, sites", FULL, "own", 2), ("control: sites from a map turned by 180 deg", ("sites",), "turned", 2), ("control: no phase field, front 3 pixels wide", (), "own", 3), ("control: no phase field, front 4 pixels wide", (), "own", 4)]
for tag, a in (("CC", CC), ("HH", HH)):
    print(f"\n{a.name:48s} amount   how much (error)           where (overlap)        placement              started away from walls")
    print(f"   {'(measured)':45s} {(~a.red[a.test])[:, a.red[0] & a.ok].mean():.2f}")
    for lab, parts, kind, front in tests:
        if "voltage" in parts and a.lam is None: continue
        pfs = [p if kind == "own" else p[:, ::-1, ::-1] for p in a.pf] if set(parts) & set(FULL) else [None]
        q = results[tag]["both"] if parts == FULL else results[tag]["pixel"] if not parts and front == 2 else [score(a, p, parts, front) for p in pfs]
        print(f"   {lab:45s} {np.median([(~s['maps'][a.test])[:, a.red[0] & a.ok].mean() for s in q]):.2f}     {spread([error(a, s['share']) for s in q], '{:.3f}'):26s} {spread([place(a, s['where']) for s in q], '{:.2f}'):22s} {spread([place(a, placement(a, ~s['maps'])) for s in q], '{:.2f}'):22s} {np.median([away_from_walls(a, s['maps']) for s in q]):.0%}")

# %% [markdown]
# ### The combined equation at work in one frame
#
# Left: the pixels that may switch. Middle: the two halves of the sum, pixel terms and phase-field terms. Right: the probability they give together.
#
# In the lower left the phase field offers many start sites (blue), but the pixel terms there are strongly negative and the probability stays near zero. This grain does not switch in the measurement either. So the pixel model corrects the phase field, and the phase field adds places the pixel model does not have.

# %%
a, pf, best = CC, CC.pf[0], results["CC"]["both"][0]; k = 10; mu, sd, w = best["model"]; red = best["maps"]; age = np.zeros(a.ok.shape)
for j in range(k): age = np.where(step_features(a, red[j], age, j, pf, FULL)[0], age + 1, 0)
may, P, S = step_features(a, red[k], age, k, pf, FULL); n = P.shape[1]; z = (np.c_[P, S] - mu) / sd * w[:-1]
wall = red[k] & a.ok & (ndi.distance_transform_edt(red[k] | ~a.ok) <= 2); site = may & ~wall
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6), layout="constrained")
for a_, title, val in ((ax[1], "pixel terms (log-odds)", z[:, :n].sum(1)), (ax[2], "phase-field terms (log-odds)", z[:, n:].sum(1)), (ax[3], "probability to switch", 1 / (1 + np.exp(-(z.sum(1) + w[-1]))))):
    m = np.full(a.ok.shape, np.nan); m[may] = val; lim = dict(cmap="RdBu_r", vmin=-5, vmax=5) if "odds" in title else dict(cmap="Purples", vmin=0, vmax=1); a_.imshow(red[k], cmap=ListedColormap(["#dfe9f5", "#f6e3e1"]), origin="lower")
    plt.colorbar(a_.imshow(m, origin="lower", **lim), ax=a_, shrink=0.8); a_.set_title(title, fontsize=11)
show = np.where(red[k], 1, 0); show = np.where(wall, 2, show); show = np.where(site, 3, show); ax[0].imshow(show, cmap=ListedColormap(["#dfe9f5", "#f6e3e1", ORANGE, BLUE]), vmin=0, vmax=3, origin="lower")
ax[0].set_title(f"frame {k}: may switch at a wall (orange)\nor at a phase-field site (blue)", fontsize=11)
for a_ in ax: a_.set(xticks=[], yticks=[])
plt.show()
print(f"CC frame {k}: {wall.sum()} pixels may switch at a wall, {site.sum()} more at phase-field sites")
print(f"spread of the log-odds over these pixels: pixel terms {z[:, :n].sum(1).std():.2f}, phase-field terms {z[:, n:].sum(1).std():.2f}")

# %% [markdown]
# ## 5. The pixel model step by step
#
# How good is the probability itself? Here the pixel model is applied to the **measured** map of every frame in CC. The mean probability of the pixels that may switch (within 2 pixels of a wall) is compared with the share of them that did switch in this step.

# %%
def probability_by_step(a):
    """Pixel model on the measured maps: mean probability of the pixels that may switch, and the share of them that did switch, for every bias step."""
    mu, sd, w = results["CC"]["pixel"][0]["model"]; age, out = np.zeros(a.ok.shape), []
    for k in range(a.T - 1):
        may, P, _ = step_features(a, a.red[k], age, k, None, ()); p = 1 / (1 + np.exp(-((P - mu) / sd @ w[:-1] + w[-1])))
        near = ndi.uniform_filter((~a.red[k]).astype(float), 7)[may]; few, many = near <= np.quantile(near, 0.25), near >= np.quantile(near, 0.75)
        out.append((p.mean(), (~a.red[k + 1][may]).mean(), p[few].mean(), p[many].mean())); age = np.where(may, age + 1, 0)
    return 100 * np.array(out)

steps = probability_by_step(CC)
print("bias after the step   mean probability   measured share   probability at pixels with few / many switched neighbours")
for k, (p, y, few, many) in enumerate(steps): print(f"      {CC.V[k + 1]:+5.1f} V           {p:4.1f} %            {y:4.1f} %            {few:4.1f} / {many:4.1f} %{'' if k + 1 <= CC.train else '   (not used for training)'}")
fig, ax = plt.subplots(figsize=(7, 3.4), layout="constrained")
ax.axvspan(CC.V[CC.train] + 0.25, CC.V[-1] + 0.25, color="#FDF3E1", lw=0); ax.text(CC.V[CC.train] + 0.4, 2, "not used for training", color="#8A6D2F", fontsize=9)
ax.plot(CC.V[1:], steps[:, 0], color=ORANGE, lw=2.4, label="pixel model, mean probability"); ax.plot(CC.V[1:], steps[:, 1], "o", color=INK, ms=5, label="measured share that switched")
ax.set(xlabel="bias after the step (V)", ylabel="pixels at a wall (%)", ylim=(0, 60)); ax.legend(frameon=False, loc="upper left"); ax.spines[["top", "right"]].set_visible(False); plt.show()

# %% [markdown]
# Over the training steps the probability follows the measured share, from a few percent to about 40 to 45 % at +6.0 V. It is about twice as high at pixels that are mostly surrounded by switched neighbours, for example at the tips of the red lamellae, so tips retract faster than long
# sides. In the last three steps, which were not used for training, the model overestimates the probability (43 to 49 %, measured 21 to 28 %).
#
# ## 6. Aging at repeated bias (HH)
#
# In HH the bias returns to +8.5 V four times after the first visit. How much area switches at each visit, in the measurement and in the phase-field model?

# %%
a = HH; visits = np.flatnonzero(np.isclose(a.V, 8.5)); pf, okc = a.pf[..., ::2, ::2], a.ok[::2, ::2]              # the simulation on its own cells
measured = np.array([100 * (a.red[k - 1] & ~a.red[k] & a.ok).sum() / a.ok.sum() for k in visits])
model = np.array([[100 * (~r[k - 1] & r[k] & okc).sum() / okc.sum() for k in visits] for r in pf])
print("newly switched area at the visits of +8.5 V, % of the image (frames " + ", ".join(map(str, visits)) + ")")
print("   measured                         ", "  ".join(f"{x:.2f}" for x in measured)); print("   phase-field model, median of five", "  ".join(f"{x:.2f}" for x in np.median(model, 0)))
fig, ax = plt.subplots(figsize=(6, 3.2), layout="constrained"); x = np.arange(1, len(visits) + 1)
ax.plot(x, measured, "o-", color=INK, lw=2, label="measured"); ax.fill_between(x, model.min(0), model.max(0), color=BLUE, alpha=0.16, lw=0); ax.plot(x, np.median(model, 0), "o-", color=BLUE, lw=2, label="phase-field model (median and range of five runs)")
ax.set(xlabel="visit of +8.5 V", ylabel="newly switched area (% of the image)", xticks=x, ylim=(0, None)); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False); plt.show()

# %% [markdown]
# The same bias switches less and less area, in the measurement (1.0 to 0.4 % of the image) and in the phase-field model (0.5 to 0.1 %, median). In the model, switching continues at a repeated bias because the screening charge follows the polarization with a delay, and it fades as the charge catches up.
#
# ## 7. What this shows
#
# **What the phase field adds to the equation**
#
# - **Only the start sites have an effect.** The other phase-field terms (where, how much, lamella voltage) change almost nothing once the pixel terms are there. About 6 % of the switched area starts at such a site; the rest grows from there by wall motion.
# - **CC:** the start sites correct the amount. The switched share in the test frames goes from 0.56 to 0.70 (measured 0.69), and the overlap from 0.66 to 0.80.
# - **HH:** they improve the places (0.19 to 0.66) and spoil the amount (0.86 switched, measured 0.63).
#
# **Is it the physics of the phase field?** The controls say: not shown yet.
#
# - In CC, a pixel model with a front of 3 pixels and no phase field does just as well (error 0.032, overlap 0.79, placement 0.65), and a front of 4 pixels has a better map (0.78). So in CC the test shows that switching must be allowed a little farther from the walls. It does not show that the phase-field places are needed.
# - In HH, the correct map has the best placement (0.66), but the turned map comes close (0.60, the ranges touch) and wide fronts give 0.40 and 0.58.
#
# **Compared with KAI**
#
# - KAI describes how much switches with four numbers, and in HH it is the best model for that. It has no map: the pixel, phase-field and combined models answer a question that KAI cannot.
# - In CC the combination predicts the amount in the later frames better than KAI fitted to the same early frames (0.035 against 0.051). This KAI error changes with the version of the measured maps (0.071 in `experiment_pzt.ipynb`).
#
# **Limits**
#
# - Training and test frames come from the same sweep. This is a split in time and not a test on a new area.
# - The settings of the phase-field model were chosen on the whole CC series, so for the phase-field part the CC test frames are not new. HH was never used for them.
# - The pixel model here is a short version of the one in `experiment_pzt.ipynb`: one area at a time, and no switching back. Its numbers differ from those of that notebook.
# - Only the sweeps with positive bias are shown. On the return sweep the measured maps depend on how the background of some frames is treated (see `experiment_pzt.ipynb`).
