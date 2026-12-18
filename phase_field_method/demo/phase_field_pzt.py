# %% [markdown]
# # Phase-field model of tip-driven switching in PZT
#
# One notebook (numpy, scipy, matplotlib and two small data files, `first_frame_HH.npz` and `stored_runs.npz`, in the same folder). It holds two models with the same energy and the same published PZT 60/40 constants:
#
# 1. **2D model of the measured area.** Starts from the first measured frame, applies the measured bias steps with a scanned tip and returns the domain map of every frame. The notebook shows step by step how the first frame becomes the starting state.
# 2. **3D film with a tip.** A film with a free surface and inclined twin walls. A round tip writes a domain, then the bias is turned off.
#
# It also derives the two sets of equations we use: the evolution equation (from the energy) and the equation for the switching voltage of a lamella (from the model). The second one is checked against a numerical solution for one spot and in the 3D film.
# Two longer calculations, the memory of the first loop and the bias sweeps of the film, are evaluated from stored runs of the same code; switches in the cells compute them again.
#
# Both models solve the same equation for the polarization vector $\mathbf P$:
#
# $$\frac{\partial\mathbf P}{\partial t}=-L\left[\frac{\partial f_{\rm Landau}}{\partial\mathbf P}-g\nabla^2\mathbf P+\frac{\partial f_{\rm elastic}}{\partial\mathbf P}-\mathbf E\right]$$
#
# Up is $P_3>0$. Positive tip bias writes down. Time is counted in solver units; the model has no calibrated time in seconds.
# The equations are explained in `PHASE_FIELD_METHOD.md`.

# %%
import time
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy import fft, ndimage, sparse
from scipy.spatial.transform import Rotation

EPS0, EPS_B = 8.8541878128e-12, 7.0                        # background permittivity of the ferroelectric
# PbZr0.6Ti0.4O3 at 300 K: Haun et al., Ferroelectrics 99, 13 (1989), as tabulated in arXiv:2011.07264 (SI units)
a1, a11, a12, a111, a112, a123 = -7.904e7, 1.369e8, 2.391e8, 2.713e8, 1.213e9, -5.690e9
Q11, Q12, Q44 = 0.0726, -0.02708, 0.06293                  # electrostriction, Q44 in the engineering convention
s11, s12, s44 = 8.8e-12, -2.9e-12, 24.6e-12                # elastic compliances
# setup values, chosen on the first bias series
DEPTH, DEAD, EPS_D = 262.364173988014e-9, 1.1601677898437375e-9, 10.0       # responding depth, dead layer and its permittivity
DWELL, TAU_SCR, STAB = 2.2036411355761687, 0.6437176786478065, 8.0         # tip dwell, screening time (frames), stabilizer
CMAP = LinearSegmentedColormap.from_list("down_up", ["#1c5cab", "#86b6ef", "#f0efec", "#f0a08a", "#b3361f"])

# %% [markdown]
# ## From the energy to the evolution equation
#
# **Step 1. Write the energy.** The polarization $\mathbf P(\mathbf r,t)$ is the only unknown. The film has the free energy
#
# $$F=\int\Big[f_{\rm Landau}(\mathbf P)+\tfrac g2|\nabla\mathbf P|^2+\tfrac12\,C_{ijkl}\,(\varepsilon_{ij}-\varepsilon^0_{ij})(\varepsilon_{kl}-\varepsilon^0_{kl})-\mathbf P\cdot\mathbf E-\tfrac12\varepsilon_0\varepsilon_b E^2\Big]\,dV$$
#
# - Landau energy: a sixth-order polynomial in the crystal axes. It sets the eight $\langle111\rangle$ directions of PZT 60/40 and $P_s$.
# - Gradient energy: the cost of a domain wall.
# - Elastic energy: $\varepsilon^0_{ij}=Q_{ijkl}P_kP_l$ is the strain the crystal wants. Neighbours that want different strains push on each other.
# - Electric energy: the field $\mathbf E$ comes from the tip, from the polarization itself and from the surface charge.
#
# **Step 2. Let the fast fields relax.** Sound and charge in the electrodes are much faster than domain walls. So the displacement $\mathbf u$ and the potential $\varphi$ are always in equilibrium with the present $\mathbf P$:
#
# $$\partial_j\big[C_{ijkl}(\varepsilon_{kl}-\varepsilon^0_{kl})\big]=0,\qquad \varepsilon_0\varepsilon_b\nabla^2\varphi=\nabla\cdot\mathbf P,\qquad \mathbf E=-\nabla\varphi$$
#
# Both are linear, so each wave vector can be solved on its own (Fourier transform). That is why the code is short.
#
# **Step 3. Let the polarization go downhill.** The simplest law that always lowers the energy is $\partial\mathbf P/\partial t=-L\,\delta F/\delta\mathbf P$, because then $dF/dt=-L\int|\delta F/\delta\mathbf P|^2dV\le0$ at fixed voltage. Taking
# the variation term by term gives the equation at the top:
#
# | Energy | Its part of $-\delta F/\delta P_i$ |
# |---|---|
# | Landau | $-\partial f_{\rm Landau}/\partial P_i$ |
# | gradient | $+g\nabla^2P_i$ (integration by parts) |
# | elastic | $+2\,\sigma_{kl}\,Q_{klij}P_j$, with the stress $\sigma=C(\varepsilon-\varepsilon^0)$ |
# | electric | $+E_i$ |
#
# **Step 4. Step in time.** The stiff linear terms (gradient, depolarizing field) are taken at the new time, the rest at the old time. With $\tau$ in units of $1/(L|a_1|)$ and a stabilizer $S$:
#
# $$\Big[1+\tau S+\tfrac{\tau g}{|a_1|}k^2-\tfrac{\tau}{|a_1|}\mathsf M(\mathbf k)\Big]\hat{\mathbf P}^{\,\rm new}=(1+\tau S)\,\hat{\mathbf P}-\tfrac{\tau}{|a_1|}\big(\hat{\mathbf f}_{\rm Landau}+\hat{\mathbf f}_{\rm elastic}-\hat{\mathbf E}_{\rm tip,\,charges}\big)$$
#
# $\mathsf M(\mathbf k)$ is the 3 x 3 matrix that gives the depolarizing field from $\hat{\mathbf P}$. No rule says where a wall should be or how fast it moves; that follows from the energy.
#
# ## Shared physics: Landau force, electrostriction, stiffness

# %%
def landau_force(P, scale=1.0):
    """dF_Landau/dP in the crystal frame (V/m); `scale` is the random landscape of a1."""
    s, out = P * P, np.empty_like(P)
    for i, (j, k) in enumerate(((1, 2), (0, 2), (0, 1))):
        out[i] = P[i] * (2 * (a1 * scale) + 4 * a11 * s[i] + 2 * a12 * (s[j] + s[k]) + 6 * a111 * s[i] * s[i]
                         + a112 * (4 * s[i] * (s[j] + s[k]) + 2 * (s[j] * s[j] + s[k] * s[k])) + 2 * a123 * s[j] * s[k])
    return out

PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))     # order of the strain components and of the products P_i P_j

def strain_map(R):
    """6x6 matrix: products (P1P1, P2P2, P3P3, P2P3, P1P3, P1P2) -> stress-free strain, for a crystal turned by R."""
    Q = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            Q[i, i, j, j] = Q11 if i == j else Q12
    for i in range(3):
        for j in range(3):
            if i != j:
                Q[i, j, i, j] = Q[i, j, j, i] = Q44 / 4
    Q = np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, Q)
    return np.array([[Q[i, j, k, l] + (Q[i, j, l, k] if k != l else 0) for k, l in PAIRS] for i, j in PAIRS])

def products(P):
    return np.stack([P[i] * P[j] for i, j in PAIRS])

def elastic_force(P, t):
    """dF_elastic/dP from t = (stress, shear counted twice) . strain_map."""
    return np.stack([-(2 * P[0] * t[0] + P[2] * t[4] + P[1] * t[5]), -(2 * P[1] * t[1] + P[2] * t[3] + P[0] * t[5]),
                     -(2 * P[2] * t[2] + P[1] * t[3] + P[0] * t[4])])

den = (s11 - s12) * (s11 + 2 * s12)                          # isotropic stiffness: Voigt average of the cubic one
c11, c12, c44 = (s11 + s12) / den, -s12 / den, 1 / s44
MU, LAM = (c11 - c12 + 3 * c44) / 5, (c11 + 4 * c12 - 2 * c44) / 5

p = np.linspace(0.01, 1.2, 2400); q = p ** 2 / 3             # spontaneous polarization along <111>
PS = p[np.argmin(3 * a1 * q + 3 * (a11 + a12) * q ** 2 + (3 * a111 + 6 * a112 + a123) * q ** 3)]
AXES = np.array([[a, b, c] for a in (1, -1) for b in (1, -1) for c in (1, -1)], float) / np.sqrt(3) * PS
print(f"P_s = {PS:.3f} C/m^2 along <111>;  mu = {MU / 1e9:.1f} GPa, lambda = {LAM / 1e9:.1f} GPa")

# %% [markdown]
# ## 1. 2D model of the measured area
#
# The polarization is uniform through the depth, so the unknowns live on the image grid (here 256 x 256 cells of 39 nm, 10 um x 10 um).
# The tip is a stripe that sweeps the rows once per frame, and each row is recorded right after the tip has passed, as in the experiment.
# Three charges or fields act at the surface: the tip potential, a screening charge that follows the polarization with a delay, and a memory
# term that stores the largest negative bias.

# %%
class Model2D:
    def __init__(self, grains, cell, orient_seed=0, seed=0, dwell=DWELL):
        self.shape = ny, nx = grains.shape
        # every grain gets one random crystal orientation (they are not measured)
        ids = np.unique(grains)
        rot = Rotation.from_quat(np.random.RandomState(orient_seed).normal(size=(len(ids), 4))).as_matrix()
        self.R, self.M = np.zeros((3, 3, ny, nx), np.float32), np.zeros((6, 6, ny, nx), np.float32)
        for g, Rg in zip(ids, rot):
            self.R[:, :, grains == g], self.M[:, :, grains == g] = Rg[:, :, None], strain_map(Rg)[:, :, None]
        self.ky = (fft.fftfreq(ny, cell) * 2 * np.pi)[:, None] * np.ones((1, nx // 2 + 1))
        self.kx = (fft.rfftfreq(nx, cell) * 2 * np.pi)[None, :] * np.ones((ny, 1))
        self.k = k = np.hypot(self.kx, self.ky)
        self.n1, self.n2 = [(v / np.where(k > 0, k, 1)).astype(np.float32) for v in (self.kx, self.ky)]
        rigid = (k == 0) | (np.abs(self.ky) >= np.abs(self.ky).max() - 1e-9) | (self.kx >= self.kx.max() - 1e-9)
        self.soft = np.where(rigid, 0, 1 / MU).astype(np.float32)
        # random landscapes: strength of the Landau well (a1) and built-in bias
        def noise(ell, s):
            f = ndimage.gaussian_filter(np.random.default_rng(s).normal(size=(ny, nx)), ell / 2, mode="wrap")
            return ((f - f.mean()) / f.std()).astype(np.float32)
        ell = 300e-9 / cell
        self.scale = np.maximum(1 + 0.2980709876801241 * noise(ell, seed) + 0.3 * noise(1.4, seed + 2), 0.05).astype(np.float32)
        self.bias = ((-1.5291455910508374 + 2.4595042367214215 * noise(ell, seed + 1)) / DEPTH).astype(np.float32)
        # semi-implicit step: gradient, depolarizing field and stabilizer are implicit, a 3x3 matrix per wave vector
        self.n_sub = int(np.ceil(dwell / 0.4))
        tau, g = dwell / self.n_sub, 2 * abs(a1) * cell ** 2
        one, zero = np.ones(k.shape, complex), np.zeros(k.shape, complex)
        A = -tau / abs(a1) * np.stack([self.field(-1j * self.kx * one, zero, zero), self.field(-1j * self.ky * one, zero, zero),
                                       self.field(zero, one, zero)], axis=1)
        for i in range(3):
            A[i, i] += 1 + tau * (STAB + g * k ** 2 / abs(a1))
        self.Ainv = np.moveaxis(np.linalg.inv(np.moveaxis(A, (0, 1), (-2, -1))), (-2, -1), (0, 1)).astype(np.complex64)
        self.ca, self.cs, self.cell = np.float32(tau / abs(a1)), np.float32(1 + tau * STAB), cell

    def field(self, rho, sig, phi_top):
        """Field averaged over the depth, from volume charge, sheet charge under the dead layer and tip potential."""
        z0 = self.k == 0
        k = np.where(z0, 1.0, self.k)
        kl, kd = np.minimum(k * DEAD, 50), np.minimum(k * DEPTH, 50)
        c, th = rho / (EPS0 * EPS_B * k ** 2), np.tanh(k * DEPTH / 2)
        top = (sig / (EPS0 * k) + EPS_D * phi_top / np.sinh(kl) + EPS_B * c * th) / (EPS_D / np.tanh(kl) + EPS_B / np.tanh(kd))
        mean = top * th / (k * DEPTH) + c * (1 - 2 * th / (k * DEPTH))
        top = np.where(z0, (sig / EPS0 + EPS_D * phi_top / DEAD) / (EPS_B / DEPTH + EPS_D / DEAD), top)
        mean = np.where(z0, 0.5 * top, mean)
        return np.stack([-1j * self.kx * mean, -1j * self.ky * mean, -top / DEPTH])

    def elastic(self, P):
        n1, n2 = self.n1, self.n2
        e0 = np.einsum("vwyx,wyx->vyx", self.M, products(P))
        s0 = (2 * MU) * e0
        s0[:3] += LAM * (e0[0] + e0[1] + e0[2])
        sh = fft.rfft2(s0)
        t1, t2, t3 = sh[0] * n1 + sh[5] * n2, sh[5] * n1 + sh[1] * n2, sh[4] * n1 + sh[3] * n2
        nt = (LAM + MU) / (LAM + 2 * MU) * (n1 * t1 + n2 * t2)
        v1, v2, v3 = (t1 - n1 * nt) * self.soft, (t2 - n2 * nt) * self.soft, t3 * self.soft
        de = fft.irfft2(np.stack([n1 * v1, n2 * v2, 0.5 * n2 * v3, 0.5 * n1 * v3, 0.5 * (n1 * v2 + n2 * v1)]), s=self.shape)
        el = -e0
        el += e0.mean(axis=(1, 2))[:, None, None]                        # no mean stress
        el[:2] += de[:2]
        el[3:] += de[2:]
        sig = (2 * MU) * el
        sig[:3] += LAM * (el[0] + el[1] + el[2])
        sig[3:] *= 2
        return elastic_force(P, np.einsum("vyx,vwyx->wyx", sig, self.M))

    def step(self, P, E_ext):
        Pc = np.stack([self.R[0, i] * P[0] + self.R[1, i] * P[1] + self.R[2, i] * P[2] for i in range(3)])
        f = landau_force(Pc, self.scale)
        F = np.stack([self.R[i, 0] * f[0] + self.R[i, 1] * f[1] + self.R[i, 2] * f[2] for i in range(3)]) + self.elastic(P)
        F[2] -= self.bias
        rh = fft.rfft2(self.cs * P - self.ca * F) + self.ca * E_ext
        return fft.irfft2(np.stack([sum(self.Ainv[i, j] * rh[j] for j in range(3)) for i in range(3)]), s=self.shape)

    def applied(self, phi, charge):
        """Field of the tip potential and of the surface charge, in Fourier space."""
        return self.field(np.zeros(self.k.shape, complex), fft.rfft2(charge), fft.rfft2(phi)).astype(np.complex64)

    def vectors(self, up):
        """From an up/down map to a polarization vector: the easy axis of the local crystal with the largest P3 of the measured sign."""
        lab = np.einsum("ijyx,nj->niyx", self.R, AXES)                    # the eight <111> axes of every cell, in image axes
        pick = np.argmax(lab[:, 2] * np.where(up, 1.0, -1.0), axis=0)
        return np.take_along_axis(lab, pick[None, None].repeat(3, 1), 0)[0].astype(np.float32)

    def relax(self, P, steps=200):
        """Zero bias, with the surface charge that screens the starting state."""
        E = self.applied(np.zeros(self.shape), -P[2].astype(float))
        for _ in range(steps):
            P = self.step(P, E)
        return P

    def run(self, V, P, rows=4, tip=80e-9, with_memory=True):
        ny, nx = self.shape
        screening, memory = -P[2].astype(float), np.zeros((ny, nx))
        C, strips = EPS0 * (EPS_B / DEPTH + EPS_D / DEAD), ny // rows
        follow = 1 - np.exp(-1 / (strips * TAU_SCR))
        images, y = np.zeros((len(V), ny, nx), np.float32), np.arange(ny, dtype=float)
        for n, v in enumerate(V):
            for b in range(strips - 1, -1, -1):                             # the tip moves from the top of the image down
                r0, r1 = b * rows, (b + 1) * rows
                phi = (v * np.exp(-0.5 * ((y - 0.5 * (r0 + r1 - 1)) / (tip * 1e9 / (self.cell * 1e9))) ** 2))[:, None] * np.ones((1, nx))
                was_up, E = P[2] >= 0, self.applied(phi, memory + screening)
                for _ in range(self.n_sub):
                    P = self.step(P, E)
                up = P[2] >= 0
                size = np.where(up != was_up, 0.0, np.abs(memory))          # the memory is erased where the cell has switched
                size = np.where(up & (phi < 0), np.maximum(size, C * np.abs(phi)), size)
                memory = -size * np.where(up, 1.0, -1.0) * with_memory
                screening = screening + follow * (-P[2] - screening)
                images[n, r0:r1] = P[2, r0:r1] / PS
        return images

# %% [markdown]
# ## From the first measured frame to the starting state
#
# The microscope does not measure the polarization vector. It gives two pictures per frame, the **amplitude** and the **phase** of the surface vibration under the tip. The model needs a vector in every cell. This is how we get from one to the other, for
# the first frame of area HH (10 um, 512 x 512 pixels, recorded at +1 V). Data: Zenodo, DOI 10.5281/zenodo.23320090.
#
# | Step | What we do | Measured or assumed |
# |---|---|---|
# | 1 | Put amplitude $A$ and phase $\phi$ together as one complex number per pixel, $z=A\,e^{i\phi}$ | measured |
# | 2 | Domains of opposite sign form two clouds in the complex plane. Project $z$ on the line through both clouds and cut halfway between their centres. This also removes the part of the signal that is the same everywhere | measured |
# | 3 | Remove single-pixel noise: 3 x 3 median filter, patches below 20 pixels are dropped. Result: an up/down map. "Up" is the state that shrinks under positive bias | measured, sign only |
# | 4 | Take every second pixel: 256 x 256 cells of 39 nm | numerical choice |
# | 5 | Give each grain a crystal orientation. The grain map is drawn by hand on the topography; the orientations are not measured, so they are drawn at random | grains measured, orientation assumed |
# | 6 | In each cell, choose among the eight $\langle111\rangle$ directions of its crystal the one with the largest $P_3$ of the measured sign. Its length is $P_s$ | assumed |
# | 7 | Put the screening charge $-P_3$ on the surface and let the state relax for 200 steps at zero bias, so that walls, strain and field find their balance | model |
#
# So the image fixes **where the polarization points up and where it points down**. Everything else in the vector (direction in the plane, size of $P_3$) comes from the crystal and the energy.

# %%
first = np.load("first_frame_HH.npz")
V, px = first["bias_V"].astype(float), float(first["pixel_nm"])                       # bias of the 39 frames, pixel size in nm
measured = np.unpackbits(first["measured_up"], axis=-1).astype(bool)                  # measured up/down maps of all frames, every second pixel

# steps 1 and 2: complex signal, line through the two clouds, cut halfway between their centres
z = first["amplitude"] * np.exp(1j * np.radians(first["phase_deg"].astype(float)))
inside = first["valid"]
d = z[inside] - z[inside].mean()
axis = np.exp(0.5j * np.angle(np.mean(d ** 2)))
signal = (z * np.conj(axis)).real
low, high = np.percentile(signal[inside], [20, 80])
for _ in range(50):
    cut = 0.5 * (low + high)
    low, high = signal[inside & (signal < cut)].mean(), signal[inside & (signal >= cut)].mean()
cut = 0.5 * (low + high)
high_side = signal > cut
# the line has no built-in direction: up is the side that still holds the red pixels of the last frame (+11.5 V)
if high_side[::2, ::2][measured[-1]].mean() < 0.5:
    signal, cut, low, high, axis, high_side = -signal, -cut, -high, -low, -axis, ~high_side

# step 3: clean up
up = ndimage.median_filter(high_side.astype(np.uint8), 3) > 0
for state in (True, False):
    patch, n = ndimage.label(up == state, np.ones((3, 3)))
    small = np.isin(patch, np.flatnonzero(np.bincount(patch.ravel()) < 20)) & (patch > 0)
    up = np.where(small, not state, up)

# steps 4 to 7: grid, crystal, easy axis, relaxation
cell, grains = 2 * px * 1e-9, first["grains"][::2, ::2].astype(int)
model = Model2D(grains, cell, dwell=DWELL * 0.67 / 0.26)                              # the lines of HH were scanned more slowly: 0.67 s instead of 0.26 s
P_start = model.vectors(up[::2, ::2])
P_relaxed = model.relax(P_start)

kept = (P_relaxed[2] >= 0) == up[::2, ::2]
print(f"step 2: the axis points at {np.degrees(np.angle(axis)):.0f} degrees; cloud centres {low:.1f} and {high:.1f}, cut at {cut:.1f} (instrument units)")
print(f"step 3: {up.mean():.1%} of the area is up; the clean-up changed {(up != high_side).mean():.1%} of the pixels")
for g in np.unique(grains):
    at = grains == g
    print(f"step 6: grain {g} ({at.mean():4.0%} of the area): |P3| = {np.abs(P_start[2][at]).mean() / PS:.2f} P_s;  after relaxation {kept[at].mean():.0%} of its cells keep the measured sign")
print(f"step 7: {kept.mean():.1%} of all cells keep the measured sign; up share {up[::2, ::2].mean():.2f} measured, {(P_relaxed[2] >= 0).mean():.2f} after relaxation")

# %%
um = len(up) * px / 1000
grey = 0.45 + 0.75 * first["relief"][..., None] / 255.0                               # slope of the topography of the same frame
BLUE, RED = (0.53, 0.71, 0.94), (0.90, 0.47, 0.44)
paint = lambda m, g: np.clip(np.where(m[..., None], RED, BLUE) * g, 0, 1)
line = lambda a: a.contour(np.linspace(0, um, 256), np.linspace(0, um, 256), grains, levels=np.arange(1.5, 6), colors="k", linewidths=0.7)
box = dict(origin="lower", extent=(0, um, 0, um), interpolation="nearest")
fig, ax = plt.subplots(2, 4, figsize=(14, 7.2), layout="constrained")
A, ph = first["amplitude"].astype(float), first["phase_deg"].astype(float)
im = ax[0, 0].imshow(A, cmap="gray", vmin=0, vmax=np.percentile(A, 99.5), **box); fig.colorbar(im, ax=ax[0, 0], shrink=0.75); ax[0, 0].set_title("1. measured amplitude")
im = ax[0, 1].imshow(ph, cmap="twilight", vmin=-180, vmax=180, **box); fig.colorbar(im, ax=ax[0, 1], shrink=0.75, ticks=[-180, 0, 180]); ax[0, 1].set_title("1. measured phase (deg)")
a, lim = ax[0, 2], np.percentile(np.abs(z[inside]), 99.7)
a.hexbin(z.real[inside], z.imag[inside], gridsize=70, bins="log", cmap="Greys", extent=(-lim, lim, -lim, lim), linewidths=0)
mid = cut * axis + 1j * axis * np.mean((z[inside] * np.conj(axis)).imag)
tip_, side = 1.1 * (high - low) * axis, 0.6 * (high - low) * 1j * axis
a.plot([(mid - tip_).real, (mid + tip_).real], [(mid - tip_).imag, (mid + tip_).imag], color="#1a1a19", lw=1.2)
a.plot([(mid - side).real, (mid + side).real], [(mid - side).imag, (mid + side).imag], "--", color="#1a1a19", lw=1.6)
for c, col, t in ((high, "#b3361f", "up"), (low, "#1c5cab", "down")):
    q = mid + (c - cut) * axis; a.plot(q.real, q.imag, "o", ms=9, color=col, mec="w"); a.annotate(t, (q.real, q.imag), xytext=(8, 8), textcoords="offset points", color=col, fontweight="bold", bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
a.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="A cos(phase)", ylabel="A sin(phase)", title="2. two clouds and the cut (dashed)")
ax[0, 3].imshow(paint(up, grey), **box); ax[0, 3].set_title("3. up/down map")
ax[1, 0].imshow(paint(up[::2, ::2], 1.0), **box); ax[1, 0].set_title("4, 5. cells of 39 nm and grains"); line(ax[1, 0])
for a, P, t in ((ax[1, 1], P_start, "6. $P_3$ of the chosen easy axis"), (ax[1, 2], P_relaxed, "7. $P_3$ after relaxation")):
    im = a.imshow(P[2] / PS, cmap=CMAP, vmin=-1, vmax=1, **box); line(a); a.set_title(t)
fig.colorbar(im, ax=ax[1, 1:3], shrink=0.75, label="$P_3/P_s$")
lost = np.full((*kept.shape, 3), 0.93); lost[~kept & up[::2, ::2]], lost[~kept & ~up[::2, ::2]] = RED, BLUE
ax[1, 3].imshow(lost, **box); line(ax[1, 3]); ax[1, 3].set_title("7. cells with the sign lost")
for a in ax.ravel():
    if a is not ax[0, 2]: a.set(xticks=[], yticks=[])
plt.show()

# %% [markdown]
# **What the conversion keeps and what it loses.** The large domains and the wide red lamellae survive. Most of the loss is in thin red stripes: they are only a few cells wide, the walls of this model are about one cell (39 nm) wide, and the random crystal
# may not favour them. The share that is up falls from 0.34 to 0.31 here, and to 0.27 during the first scan at +1 V. From then on the model starts slightly too blue.
#
# We also tried starts that stay closer to the first frame, with the same setup values:
#
# | Start | Sign kept after relaxation | Error of the up share, all frames | Overlap of the switched region, last frame |
# |---|---|---|---|
# | **up/down map, cells of 39 nm (used here)** | 96 % | 0.067 | **0.64** |
# | signal strength of frame 0 as the size of $P$ | 89 % | 0.087 | 0.64 |
# | the same, with slower walls near grain boundaries | 89 % | 0.085 | 0.64 |
#
# All rows are medians of five runs with different random crystals. The signal strength does not help: weak cells flip while the state relaxes. So we use the plain up/down map.

# %% [markdown]
# ## The run: 39 frames from +1 V to +11.5 V
#
# The tip scans the area once per frame with the measured bias. The whole run takes about 3.5 minutes on a laptop and longer on Colab, so the cell computes the first frames and compares them with a stored run of the same code. Set `LIVE = 39` to compute all of it.

# %%
LIVE = 3
t0 = time.time()
images = model.run(V[:LIVE], P_relaxed)
stored = first["run_P3_percent"].astype(np.float32) / 100
print(f"{LIVE} frames in {time.time() - t0:.0f} s; cells whose sign differs from the stored run: {((images > 0) != (stored[:LIVE] > 0)).sum()} of {images.size}")
if LIVE < len(V):
    images = stored

state, share, data_share = images > 0, (images > 0).mean((1, 2)), measured.mean((1, 2))
gone, model_gone = measured[0] & ~measured, measured[0] & ~state                       # switched region: up in the first frame, down now
overlap = np.array([(a & b).sum() / max((a | b).sum(), 1) for a, b in zip(gone, model_gone)])
n0 = measured[0].sum(); m, c = gone.sum((1, 2)) / n0, model_gone.sum((1, 2)) / n0
print(f"error of the up share, frames 1 to 38: {np.abs(share - data_share)[1:].mean():.3f}")
print(f"overlap with the measured switched region: {overlap[-1]:.2f} in the last frame, {overlap[27:].mean():.2f} on average over frames 27 to 38")
for g in np.unique(grains):
    at = (grains == g) & measured[0]
    if at.sum() > 500: print(f"   grain {g}: up at the end, of what was up at the start: measured {measured[-1][at].mean():.0%}, model {state[-1][at].mean():.0%}")

# %%
show = [0, 8, 16, 22, 30, 38]
fig, ax = plt.subplots(2, 6, figsize=(14, 5.2), layout="constrained")
soft = grey[::2, ::2]
for j, n in enumerate(show):
    for i, (name, m_) in enumerate((("measured", measured), ("2D phase-field model", state))):
        a = ax[i, j]; a.imshow(paint(m_[n], soft), **box)
        line(a); a.set(xticks=[], yticks=[])
        if j == 0: a.set_ylabel(name, fontsize=12)
    ax[0, j].set_title(f"frame {n}, {V[n]:+.1f} V")
plt.show()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
ax[0].plot(data_share, "o", ms=5, color="#1a1a19", label="measured"); ax[0].plot(share, lw=2, color="#2a78d6", label="2D phase-field model"); ax[0].set(ylabel="share of the area that is up", ylim=(0, 0.4), title="How much")
ax[1].plot(np.arange(1, 39), overlap[1:], lw=2, color="#2a78d6", label="2D phase-field model"); ax[1].set(ylabel="overlap with the measured region", ylim=(0, 1), title="Where")
for a in ax: a.set_xlabel("frame (bias +1 to +11.5 V)"); a.legend(frameon=False); a.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# **How to read it.** Black lines: grain boundaries. Gray shading: the measured topography, also in the model row, so that both can be compared place by place.
#
# - **What the model gets right:** switching goes on step by step with rising bias, and the amount falls along the same kind of curve, about 0.07 lower on average. In the large middle grain the red area shrinks to a few percent, and part of what remains sits at its right
#   end in both rows. The red stripes of the lower left grain disappear (model: by 6.5 V, measured: nearly gone at 8.5 V).
# - **What it gets wrong:** the grain at the lower right stays mostly red in the experiment (76 % of its red area is left at +11.5 V) and mostly switches in the model (28 % left). Its measured switching bias is the highest of all grains, and the model does not know this.
#   In the middle grain the measured wall sweeps from left to right along the lamellae; in the model the red area shrinks from the top and breaks into round islands, because thin twin lamellae do not survive in cells of 39 nm. In the first frame the model is already too blue.
# - **How good are the places?** The overlap grows through the sweep. Part of this growth comes from the growing switched area alone; notebook 3 corrects the overlap for the switched amount (placement score).
#
# **What was fixed before this run.** The setup values (depth, dead layer, built-in bias, random landscape, screening time) were chosen on the other area, CC. Nothing was fitted to HH; only the dwell time of the tip was scaled with the measured line time. Two things to keep in mind:
#
# - The crystal orientations are random. This is draw 0, the best of five (overlap in the last frame 0.63 to 0.68, error 0.065 to 0.082). Try `Model2D(grains, cell, orient_seed=1, dwell=DWELL * 0.67 / 0.26)`.
# - The screening charge relaxes per frame here. If it relaxed per second, the error would be about twice as large (see `PHASE_FIELD_METHOD.md`).
#
# HH was measured with positive bias only, so this run shows forward switching and no return. The memory term of the model is active only under negative bias and plays no role here. It is tested next.
#
# ## 2. Memory of the first loop (area CC)
#
# Area CC was taken through two loops: first to +10.5 and -9.5 V, then, in the series DD, with twice the bias. Do places that switched forward and back in the first loop switch forward again at the same bias? In the measurement almost none of them do. Only 0.6 % switch again
# before the bias exceeds the largest value of the first loop (section 5 of `experiment_pzt.ipynb`).
#
# In the model a **memory term** stands for this. Places that stay up under negative bias keep a charge set by the largest negative tip potential $\phi$ since they last switched,
#
# $$\sigma_m=-C\,|\phi|_{\max}\,\mathrm{sign}(P_3),\qquad C=\varepsilon_0\left(\frac{\varepsilon_b}{D}+\frac{\varepsilon_d}{d}\right)$$
#
# and the charge is erased when the place switches. It acts like a built-in bias that keeps the place up.
#
# The test uses `Model2D` from above on area CC (128 x 128 cells of 31 nm, three grains, measured first map) and the bias of both loops. There are ten runs: five random draws of the crystal orientations, each with the memory term and without it. **Nothing is fitted again when the term is
# switched off**, and nothing else changes. The recorded up/down maps of the runs are stored. Set `LIVE_MEMORY = True` to compute the first draw again (about one minute).

# %%
LIVE_MEMORY = False
runs = np.load("stored_runs.npz")
V2 = runs["cc_V"].astype(float)                                                          # frames 0 to 80: first loop; from frame 81 on: second loop, up to +20.5 V
maps = {name: np.unpackbits(runs[key], axis=-1).reshape(5, 102, 128, 128).astype(bool) for name, key in (("with the memory term", "with_memory"), ("without it", "without_memory"))}
if LIVE_MEMORY:
    area = Model2D(runs["cc_grains"].astype(int), float(runs["cc_cell_nm"]) * 1e-9)
    start = area.relax(area.vectors(runs["cc_up_first"]))
    for name, on in (("with the memory term", True), ("without it", False)):
        again = area.run(V2, start.copy(), with_memory=on) >= 0
        print(f"draw 0 {name}: {(again != maps[name][0]).sum()} of {again.size} values differ from the stored run")
        maps[name][0] = again

def switched_again_early(up):
    """Of the cells that switched forward (by +10.5 V) and back (by -9.5 V) in the first loop: share that switches forward again below +10.5 V."""
    both = up[0] & ~up[21] & up[61]
    down = ~up[62:]                                                                      # the rising bias from -9.5 to +20.5 V
    first_time = V2[62 + down.argmax(0)]
    return (both & down.any(0) & (first_time < V2[:62].max())).sum() / both.sum()

fig, ax = plt.subplots(figsize=(7, 2.3), layout="constrained")
for y, (name, up) in enumerate(maps.items()):
    part = 100 * np.array([switched_again_early(u) for u in up])
    print(f"{name:21s}: {', '.join(f'{x:.1f}' for x in part)} %   median {np.median(part):.0f} %")
    ax.plot(part, np.full(5, y), "o", ms=9, color="#2a78d6", alpha=0.6, clip_on=False); ax.plot([np.median(part)] * 2, [y - 0.25, y + 0.25], color="#1a1a19", lw=2)
ax.axvline(0.6, color="#b3361f", lw=1.5); ax.text(2.5, 0.5, "measured 0.6 %", color="#b3361f", va="center")
ax.set(yticks=[0, 1], yticklabels=list(maps), ylim=(1.5, -0.5), xlim=(0, 100), xlabel="switched again too early (% of the places that switched back)"); ax.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# With the memory term the model keeps almost all of these places up until the bias exceeds the first maximum, as in the measurement. Without it nearly all of them switch again too early, many of them already at negative bias, because the built-in bias points down. So the memory is needed.
# The term describes it but does not explain it: its charge corresponds to 1.5 to 3 times $P_s$, which is too large for a real surface charge.
#
# ## 3. 3D film with a tip
#
# The film is resolved in depth. Its bottom is held and grounded, its top is free, with the same dead layer and the same screening charge as above. It starts fully up, with
# twin lamellae of two variants, [111] and [1-11], on inclined (101) walls.
# The small box below (500 nm x 500 nm x 250 nm) uses a tip of 60 nm and runs in about a minute on a laptop and a few minutes on Colab. `PHASE_FIELD_METHOD.md` lists larger runs with `n=128` (1 um) and a tip of 80 nm. They take several times longer.

# %%
class Film3D:
    def __init__(self, n=64, nz=32, cell=7.8125e-9, tau=DWELL / 6, R=np.eye(3)):
        self.n, self.nz, self.cell, self.tau, self.R = n, nz, cell, tau, R                            # R turns the crystal in the film
        kx, ky = 2 * np.pi * fft.rfftfreq(n)[None, :], 2 * np.pi * fft.fftfreq(n)[:, None]            # wave numbers in 1 / cell
        self.kx, self.ky = np.where(np.abs(kx) > 3.14, 0, kx) + 0 * ky, np.where(np.abs(ky) > 3.14, 0, ky) + 0 * kx
        qz = np.pi * np.arange(nz) / nz
        self.grad = 2 * abs(a1) * (kx ** 2 + ky ** 2 + qz[:, None, None] ** 2)                        # g k^2 with the wall parameter = one cell
        self.damp = 1 + tau * (STAB + self.grad / abs(a1))
        I, low, Z = np.eye(nz), np.eye(nz, k=-1), np.zeros((nz, nz))
        # electrostatics: potential on the faces above the cells, zero at the bottom face, dead layer at the top face
        self.D, self.A, top = I - low, 0.5 * (I + low), np.diag(np.eye(nz)[-1])
        self.Cd, beta = EPS0 * EPS_D / DEAD, EPS_D / DEAD * cell / EPS_B
        c = tau / (EPS0 * EPS_B * abs(a1)) / (1 + tau * STAB)
        k2 = (self.kx ** 2 + self.ky ** 2)[..., None, None]
        self.G = np.linalg.inv(k2 * (self.A.T @ self.A) + self.D.T @ self.D + beta * top)
        self.Gimp, self.imp = np.linalg.inv(k2 * (self.A.T @ self.A) + self.D.T @ self.D + beta / (1 + c) * top), c / (1 + c)
        # elasticity: u1, u2 at the cell centres, u3 on the faces; strain = (B0 + i kx Bx + i ky By) u; lengths in cells, stiffness in MU
        Dz, Av, half = I - low, 0.5 * (I + low), 0.5 * I
        Dz[0, 0], Av[0, 0] = 2.0, 1.0                                                                  # the bottom is held
        B0 = np.block([[Z, Z, Z], [Z, Z, Z], [Z, Z, I - low], [Z, 0.5 * Dz, Z], [0.5 * Dz, Z, Z], [Z, Z, Z]])
        Bx = np.block([[I, Z, Z], [Z, Z, Z], [Z, Z, Z], [Z, Z, Z], [Z, Z, 0.5 * low], [Z, half, Z]])
        By = np.block([[Z, Z, Z], [Z, I, Z], [Z, Z, Z], [Z, Z, 0.5 * low], [Z, Z, Z], [half, Z, Z]])
        w = np.ones(nz); w[0] = 0.5
        C = np.kron(np.diag([1, 1, 1, 0, 0, 0]), 2 * I) + np.kron(np.diag([0, 0, 0, 1, 0, 0]) + np.diag([0, 0, 0, 0, 1, 0]), 4 * np.diag(w)) + np.kron(np.diag([0, 0, 0, 0, 0, 1]), 4 * I)
        C[:3 * nz, :3 * nz] += np.kron(np.ones((3, 3)), LAM / MU * I)
        T = np.kron(np.diag([1, 1, 1, 0, 0, 1]), I) + np.kron(np.diag([0, 0, 0, 1, 1, 0]), Av)         # strain at the centres -> where it is stored
        kx1, ky1 = self.kx.reshape(-1, 1, 1), self.ky.reshape(-1, 1, 1)
        B = B0 + 1j * kx1 * Bx + 1j * ky1 * By
        self.Kinv = np.linalg.inv(np.conj(np.swapaxes(B, 1, 2)) @ C @ B).astype(np.complex64)
        csr = sparse.csr_matrix
        self.Bt, self.TC, self.TCT = [csr(b.T @ C @ T) for b in (B0, Bx, By)], [csr(T.T @ C @ b) for b in (B0, Bx, By)], csr(T.T @ C @ T)
        self.M = strain_map(R)
        self.V_tip, self.charge = 0.0, np.zeros((n, n))
        self.scale, self.bias, self.f, self.frozen = 1.0, 0.0, 0.0, 0.0                              # random landscape, built-in field, trapped share f and its charge

    def charges(self, P):                                                  # bound charge of P on the faces
        return (-1j * self.kx * np.tensordot(self.A.T, P[0], 1) - 1j * self.ky * np.tensordot(self.A.T, P[1], 1) + np.tensordot(self.D.T, P[2], 1))

    def gradient(self, phi):
        m = np.tensordot(self.A, phi, 1)
        return np.stack([1j * self.kx * m, 1j * self.ky * m, np.tensordot(self.D, phi, 1)])

    def elastic(self, P):
        e0 = np.einsum("vw,wzyx->vzyx", self.M, products(P))
        eh = fft.rfft2(e0).reshape(6 * self.nz, -1)
        kx, ky = self.kx.ravel(), self.ky.ravel()
        f = self.Bt[0] @ eh - 1j * kx * (self.Bt[1] @ eh) - 1j * ky * (self.Bt[2] @ eh)
        u = (self.Kinv @ f.T.astype(np.complex64)[..., None])[..., 0].T   # displacements in mechanical equilibrium
        s = self.TC[0] @ u + 1j * kx * (self.TC[1] @ u) + 1j * ky * (self.TC[2] @ u) - self.TCT @ eh
        sig = MU * fft.irfft2(s.reshape(6, self.nz, self.n, -1), s=(self.n, self.n))                  # shear already counted twice
        return elastic_force(P, np.einsum("vzyx,vw->wzyx", sig, self.M))

    def step(self, P, tau_scr):
        self.charge = self.charge + (self.frozen - (1 - self.f) * P[2, -1] - self.charge) / max(tau_scr, 1)      # the screening charge follows P3 of the top layer; the share f stays
        Ph = fft.rfft2(P)
        b = self.charges(Ph)
        b[-1] += fft.rfft2(self.Cd * self.V_tip + self.charge)
        field = -self.gradient(np.einsum("yxij,jyx->iyx", self.G, b)) / (EPS0 * EPS_B)
        F = np.einsum("ij,jzyx->izyx", self.R, landau_force(np.einsum("ji,jzyx->izyx", self.R, P), self.scale)) + self.elastic(P)
        F[2] -= self.bias
        rh = -self.tau / abs(a1) * (fft.rfft2(F) + fft.idct(self.grad * fft.dct(Ph, 2, axis=1, norm="ortho"), 2, axis=1, norm="ortho") - field)
        rh = rh - self.imp * self.gradient(np.einsum("yxij,jyx->iyx", self.Gimp, self.charges(rh)))
        return P + fft.irfft2(fft.idct(fft.dct(rh, 2, axis=1, norm="ortho") / self.damp, 2, axis=1, norm="ortho"), s=(self.n, self.n))

    def twin_lamellae(self, period=250e-9):
        z, x = (np.arange(self.nz) - self.nz + 1)[:, None, None], (np.arange(self.n) + 0.5)[None, None, :]
        second = np.cos(2 * np.pi * self.cell / period * (x + z)) < 0       # (101) walls
        P = np.ones((3, self.nz, self.n, self.n)) * PS / np.sqrt(3)
        P[1] = np.where(second, -1, 1) * P[1]
        return P

# %%
def write_domain(volts=10.0, n=64, tip=60e-9, relax=200, write=300, read=500, every=50):
    film = Film3D(n)
    P = film.twin_lamellae()
    film.charge = -P[2, -1]
    r = (np.arange(n) + 0.5 - n / 2) * film.cell
    spot = np.exp(-0.5 * (r[None] ** 2 + r[:, None] ** 2) / tip ** 2)
    log = []
    for i in range(1, relax + write + read + 1):
        film.V_tip = volts * spot if relax < i <= relax + write else 0.0
        P = film.step(P, tau_scr=1 if i <= relax else 32 * TAU_SCR)
        if i >= relax and (i - relax) % every == 0:
            width = [2 * np.sqrt((P[2, layer] < 0).sum() / np.pi) * film.cell * 1e9 for layer in (-1, 0)]
            log.append((i - relax, *width, P[2].copy() / PS))
    return log

t0 = time.time()
log = write_domain()
print(f"film run: {time.time() - t0:.0f} s")
for s, top, bottom, _ in log:
    print(f"step {s:4d}  {'tip at +10 V' if 0 < s <= 300 else 'tip off     '}  width at the surface {top:4.0f} nm, at the bottom {bottom:4.0f} nm")

# %%
show = [0, 1, 3, 6, 8, 11, len(log) - 1]
fig, ax = plt.subplots(2, len(show), figsize=(14, 3.6), height_ratios=[2, 1], layout="constrained")
for j, i in enumerate(show):
    s, _, _, P3 = log[i]
    im = ax[0, j].imshow(P3[-1], cmap=CMAP, vmin=-1, vmax=1, origin="lower")
    ax[1, j].imshow(P3[:, P3.shape[1] // 2], cmap=CMAP, vmin=-1, vmax=1, origin="lower")
    ax[0, j].set_title("start" if s == 0 else f"step {s}, {'+10 V' if s <= 300 else '0 V'}")
    for a in ax[:, j]:
        a.set(xticks=[], yticks=[])
ax[0, 0].set_ylabel("surface"); ax[1, 0].set_ylabel("cut")
fig.colorbar(im, ax=ax, ticks=[-1, 0, 1], shrink=0.8).ax.set_yticklabels(["down", "0", "up"])
plt.show()

# %% [markdown]
# The domain starts at the surface under the tip and grows down through the film. At zero bias it shrinks, because this film has no defects that could hold its walls and because the walls are one cell (7.8 nm) wide, much wider than real
# ones. This is a test of the model and not a prediction of how long real domains last.
#
# ## 4. From the phase-field model to an equation for the switching voltage
#
# Question: can a charge on the surface make the switching voltage follow the twin lamellae? The model above reduces to one equation if we look at one spot of one lamella and forget the lateral structure.
#
# **Step 1. The film and its dead layer are two capacitors in series.** Let $\varphi_i$ be the potential below the dead layer, $D$ the film thickness, $d$ and $\varepsilon_d$ the thickness and permittivity of the dead layer, and
# $C_d=\varepsilon_0\varepsilon_d/d$. The displacement jumps by the surface charge $\sigma_s$ at the interface:
#
# $$C_d\,(V_{\rm tip}-\varphi_i)+P_3+\sigma_s=\frac{\varepsilon_0\varepsilon_b}{D}\,\varphi_i$$
#
# The right side is small ($\varepsilon_b d/\varepsilon_dD\approx0.003$), so the film sees the voltage
#
# $$V_{\rm eff}=V_{\rm tip}+\frac{P_3+\sigma_s}{C_d}$$
#
# **Step 2. Split the surface charge.** Before the sweep the charge has fully screened the starting state: $\sigma_s=-P_3^0$. During the sweep a share $1-f$ follows the polarization and a share $f$ stays trapped:
#
# $$\sigma_s=-f P_3^0(x)-(1-f)P_3\quad\Rightarrow\quad V_{\rm eff}(x)=V_{\rm tip}+\frac{f}{C_d}\big[P_3(x)-P_3^0(x)\big]$$
#
# The trapped charge is a built-in bias with the pattern of the lamellae, because $P_3^0(x)$ has that pattern.
#
# **Step 3. Find where the state becomes unstable.** Without trapped charge the film switches down when $V_{\rm eff}=+V_c$ and up when $V_{\rm eff}=-V_c$. Just before the jump the polarization has shrunk to $\eta P_3^0$. For a double well
# $\tfrac a2P^2+\tfrac b4P^4$ with $a<0$ the slope of the field vanishes at $a+3bP^2=0$, and the remanent value is $P^2=-a/b$, so $\eta=1/\sqrt3=0.58$. Put $P_3=\eta P_3^0$ (going down) and $P_3=-\eta P_3^0$ (going up) into step 2:
#
# $$\boxed{\;V_+(x)=V_c+(1-\eta)\,\frac{f P_3^0(x)}{C_d},\qquad V_-(x)=-V_c+(1+\eta)\,\frac{f P_3^0(x)}{C_d}\;}$$
#
# **What it says.** Both voltages move the same way from lamella to lamella, so the loop shifts. The return voltage $V_-$ moves more than the forward voltage $V_+$. The shift grows with the trapped share $f$ and with the difference of $P_3^0$ between the lamellae.
#
# **Step 4. Check it.** The next cell solves the same two capacitors with the full Landau energy, without the shortcut of step 3. It takes one spot of a lamella, raises the voltage slowly to +12 V, lowers it again and notes when $P_3$ changes sign.
# It does this for the two lamellae [111] and [1-11] of two crystals, turned by 30 and by 14.5 degrees.

# %%
def switching_voltages(lamella, f, tilt, dV=0.1, Vmax=12.0):
    """One spot of a lamella with the share f of trapped charge: starting P3, V+, V- and P3 at +Vmax."""
    up = Rotation.from_euler("x", tilt, degrees=True).as_matrix()[2]                  # surface normal in crystal axes
    C = EPS0 * (EPS_D / DEAD + EPS_B / DEPTH)
    share = EPS0 * EPS_D / DEAD / C                                                    # part of the tip voltage that reaches the film
    P = np.tile((np.array(lamella) / np.sqrt(3) * PS)[:, None], (1, len(f)))
    P0, rng, out = float(up @ P[:, 0]), np.random.default_rng(0), []
    for ramp, sign in ((np.arange(0, Vmax, dV), -1), (np.arange(Vmax, -Vmax, -dV), 1)):
        Vs = np.full(len(f), np.nan)
        for v in ramp:
            before, P = up @ P, P + 1e-5 * PS * rng.normal(size=P.shape)                # a tiny kick, so that an unstable state can leave
            for it in range(4000):
                E = -(share * v + f * (up @ P - P0) / C) / DEPTH
                step = up[:, None] * E - landau_force(P)
                P = P + 0.02 / abs(a1) * step
                if it % 50 == 49 and np.abs(step).max() < 1e-5 * abs(a1) * PS:
                    break
            Vs[np.isnan(Vs) & (np.sign(up @ P) == sign) & (np.sign(before) != sign)] = v
            if not np.isnan(Vs).any() and sign > 0:
                break
        out += [Vs] + ([up @ P] if sign < 0 else [])
    return P0, out[0], out[2], out[1]

shares, eta, Cd = np.array([0, 0.25, 0.5, 0.75, 1.0]), 1 / np.sqrt(3), EPS0 * EPS_D / DEAD
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, layout="constrained")
for a, tilt in zip(ax, (30, 14.48)):
    both = []
    for name, axis, color in (("strong lamella", (1, 1, 1), "#2a78d6"), ("weak lamella", (1, -1, 1), "#eb6834")):
        P0, Vp, Vm, P3 = switching_voltages(axis, shares, tilt)
        both.append((P0, Vp, Vm))
        Vc = (Vp[0] - Vm[0]) / 2
        a.plot(shares, Vp, "o", color=color, ms=7, label=f"{name}, {P0 / PS:.2f} $P_s$, solved")
        a.plot(shares, Vm, "s", color=color, ms=7)
        a.plot(shares, Vc + (1 - eta) * shares * P0 / Cd, "-", color=color, lw=1.5, label=f"{name}, equation")
        a.plot(shares, -Vc + (1 + eta) * shares * P0 / Cd, "-", color=color, lw=1.5)
        print(f"crystal turned by {tilt} degrees, {name}: P3 {P0 / PS:+.2f} P_s at the start, {P3[-1] / PS:+.2f} at +12 V;  all charge trapped: V+ {Vp[-1]:.1f} V, V- {Vm[-1]:.1f} V")
    (PA, Ap, Am), (PB, Bp, Bm) = both
    print(f"   strong minus weak lamella: V+ {Ap[-1] - Bp[-1]:+.1f} V (equation {(1 - eta) * (PA - PB) / Cd:+.1f}), V- {Am[-1] - Bm[-1]:+.1f} V (equation {(1 + eta) * (PA - PB) / Cd:+.1f})")
    a.set(xlabel="trapped share f", title=f"crystal turned by {tilt} degrees"); a.legend(frameon=False, fontsize=8, loc="lower right", ncols=2); a.spines[["top", "right"]].set_visible(False)
ax[0].set(ylabel="switching voltage (V)\ncircles forward, squares return", ylim=(-8, 6.5))
plt.show()

# %% [markdown]
# **How to read it.**
#
# - **The loop of each lamella shifts up with the trapped share**, and the return voltage moves more than the forward voltage, as the equation says.
# - **Crystal turned by 30 degrees:** the return voltage of the strong lamella is higher than that of the weak lamella, as predicted, but the difference is smaller than the equation.
# - **Crystal turned by 14.5 degrees:** the two lamellae switch at nearly the same voltages, and the equation fails. It assumes that $P_3$ simply changes sign. Here the polarization turns by 71 degrees instead: the strong lamella
#   lands in a state with a small $P_3$ and the weak lamella in one with a large $P_3$. The total change of $P_3$ is then about the same in both, and so is the return voltage.
#
# Two crystals are only two examples. The next cell repeats the calculation for 80 random crystal orientations and all pairs of lamellae that point up, with the bias going up to +10.5 V.

# %%
def many_crystals(f, crystals=80):
    """Voltage differences between two up lamellae of the same crystal, per P_s of difference in P3, for random crystals and trapped share f."""
    up = Rotation.random(crystals, random_state=11).as_matrix()[:, 2]                    # surface normals in crystal axes
    c, v = np.nonzero(up @ AXES.T > 0.05 * PS)                                            # all <111> lamellae that point up
    n, P = up[c].T, AXES[v].T.copy()
    C = EPS0 * (EPS_D / DEAD + EPS_B / DEPTH); part = EPS0 * EPS_D / DEAD / C
    P0, rng, found = (n * P).sum(0), np.random.default_rng(0), []
    for ramp, sign in ((np.arange(0, 10.51, 0.1), -1), (np.arange(10.4, -20.01, -0.1), 1)):
        Vs = np.full(P.shape[1], np.nan)
        for volts in ramp:
            before = (n * P).sum(0); P = P + 1e-5 * PS * rng.normal(size=P.shape)
            for it in range(3000):
                step = -n * (part * volts + f * ((n * P).sum(0) - P0) / C) / DEPTH - landau_force(P)
                P = P + 0.02 / abs(a1) * step
                if it % 50 == 49 and np.abs(step).max() < 1e-4 * abs(a1) * PS: break
            Vs[np.isnan(Vs) & (np.sign((n * P).sum(0)) == sign) & (np.sign(before) != sign)] = volts
            if sign > 0 and not np.isnan(Vs).any(): break
        found.append(Vs)
    i, j = np.nonzero((c[:, None] == c[None]) & (P0[:, None] - P0[None] > 0.1 * PS))     # pairs of the same crystal, i has the larger P3
    dP, out = P0[i] - P0[j], []
    ok = np.isfinite(found[0][i] + found[0][j] + found[1][i] + found[1][j])
    return ok.sum(), *[(dP[ok] * (Vs[i] - Vs[j])[ok]).sum() / (dP[ok] ** 2).sum() * PS for Vs in found]

for f in (0.0, 1.0):
    count, forward, back = many_crystals(f)
    print(f"trapped share {f:.0f}: {count} pairs of lamellae; difference per P_s of difference in P3: forward {forward:+.1f} V (equation {(1 - eta) * f * PS / Cd:+.1f}), return {back:+.1f} V (equation {(1 + eta) * f * PS / Cd:+.1f})")

# %% [markdown]
# On average the solved voltages follow the direction of the equation, with a smaller size on the return. Lamellae with different $P_3$ also differ in their forward voltage **without** any trapped charge (1.4 V per $P_s$). The forward sweep alone can therefore not show that charge is trapped.
#
# So we use the equation to explain the mechanism, and the solved model for numbers. Real lamellae also interact with their neighbours and change with depth, which only the 3D film holds.
#
# ## 5. The equation tested in the 3D film
#
# The equation says that switching follows the lamellae if charge is trapped **and** the two lamellae differ in $P_3$. The film can test both conditions, with neighbouring lamellae, depth and random defects included.
#
# - **Film:** 1 um x 1 um x 250 nm with lamellae of 250 nm period on inclined walls, under one large electrode. It has the same random landscape as the 2D model and is driven with the first bias sweep of CC, 0 to +10.5 V.
# - **Lamellae:** in a crystal turned by 14.5 degrees the two lamellae have different $P_3$. In a crystal that is not turned they have the same $P_3$. This is the control.
# - **Charge:** the trapped share of the screening charge is 0, one half or 1.
#
# **What is set by hand:** the trapped share and, through the angle of the crystal, the polarization of the lamellae. The film shows what the mechanism can do. It does not show that it acts in the sample.
#
# Every case was run for three random landscapes. One sweep takes about seven minutes on a laptop, so the surface maps of the 18 runs are stored and evaluated here. The function below is the calculation itself. Two of the stored runs were computed again with it: 0 and 11 of 360 448 recorded signs
# differ (14.5 degrees, all charge trapped, landscape 0; not turned, half trapped, landscape 1). Set `LIVE_FILM = True` to repeat the first of them.

# %%
LIVE_FILM = False
def smooth_noise(shape, ell, seed):
    f = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=shape), ell / 2, mode="wrap")
    return ((f - f.mean()) / f.std()).astype(np.float32)

def film_sweep(volts, f=0.0, tilt=14.4775, seed=0, frames=None):
    """First bias sweep on a film with lamellae (1 um x 1 um x 250 nm, 250 nm period). Returns the sign of P3 of the top layer in every frame and the position in the lamella period."""
    n, nz = 128, 32
    R = Rotation.from_rotvec([np.radians(tilt), 0, 0]).as_matrix()
    film = Film3D(n, nz, R=R)
    A, B, wall = R @ np.array([1, 1, 1]) * PS / np.sqrt(3), R @ np.array([1, -1, 1]) * PS / np.sqrt(3), R @ np.array([1, 0, 1]) / np.sqrt(2)      # the two lamellae and the normal of their neutral wall
    x, z = np.arange(n) + 0.5, np.arange(nz) + 0.5
    kx, ky = 2 * np.pi * 4 / n, -2 * np.pi * round(np.tan(np.radians(tilt)) * 4) / n                                                            # four periods across the box
    angle = kx * x[None, None, :] + ky * x[None, :, None] + kx * wall[2] / wall[0] * (z - z[-1])[:, None, None]
    P = np.where(np.cos(angle)[None] < 0, B[:, None, None, None], A[:, None, None, None]).astype(np.float32)
    for _ in range(1500): P = film.step(P, 0).astype(np.float32)                         # the lamellae relax; the surface charge screens them completely
    film.charge = -P[2, -1].astype(float)
    big = lambda g: np.repeat(np.repeat(g, 4, 0), 4, 1)                                  # the random landscape and the built-in bias of the 2D model, on its 31 nm cells
    film.scale = np.maximum(1 + 0.2980709876801241 * big(smooth_noise((32, 32), 9.6, seed)) + 0.3 * big(smooth_noise((32, 32), 1.4, seed + 2)), 0.05)
    film.bias = (-1.5291455910508374 + 2.4595042367214215 * big(smooth_noise((32, 32), 9.6, seed + 1))) / DEPTH
    for _ in range(300): P = film.step(P, np.inf).astype(np.float32)                     # the landscape is switched on while the surface charge is held
    film.f, film.frozen = f, f * film.charge.copy()                                      # from here on the share f stays, the rest follows the polarization
    d = (A - B) / np.sum((A - B) ** 2); top = np.einsum("j,jyx->yx", d, P[:, -1]); kr = angle[-1]
    place = np.angle(np.exp(1j * (kr + np.angle(np.mean((top - top.mean()) * np.exp(-1j * kr))))))       # 0: centre of lamella A, +-pi: centre of lamella B
    up = []
    for v in volts[:frames]:                                                             # in every frame the electrode is on for 6 steps and off for 26
        film.V_tip = float(v)
        for _ in range(6): P = film.step(P, TAU_SCR * 32).astype(np.float32)
        up.append(P[2, -1] > 0)
        film.V_tip = 0.0
        for _ in range(26): P = film.step(P, TAU_SCR * 32).astype(np.float32)
    return np.array(up), place

def over_the_period(up_start, up_later, place):
    """Share of all surface cells that switch, in eight parts of the lamella period; the runs are pooled."""
    part = np.clip(np.digitize(place.ravel(), np.linspace(-np.pi, np.pi, 9)) - 1, 0, 7)
    return np.bincount(part, (up_start & ~up_later).ravel(), 8) / np.bincount(part, minlength=8)

fig, ax = plt.subplots(1, 4, figsize=(14, 3.1), layout="constrained", width_ratios=(1.5, 1.5, 1.3, 1.3))
degrees, curves = np.arange(8) * 45 - 157.5, {}
for j, (key, name) in enumerate((("unequal", "lamellae with different $P_3$"), ("equal", "lamellae with equal $P_3$ (control)"))):
    place, P3 = runs[f"{key}_phase"] / 1000, runs[f"{key}_start"] / 100                  # (charge, landscape, y, x)
    up = np.unpackbits(runs[f"{key}_up"], axis=-1).reshape(3, 3, 3, 128, 128).astype(bool)      # (charge, landscape, frame 0 / 21 / 41, y, x)
    A = np.cos(place) > 0
    print(f"{name.replace('$', '')}: P3 of the two lamellae at the start {P3[A].mean():.2f} and {P3[~A].mean():.2f} P_s")
    im = ax[j].imshow(runs[f"{key}_cut"] / 100, cmap="gray", vmin=0.3, vmax=0.8, origin="lower", extent=(0, 1000, 0, 250)); ax[j].set(title=f"cut: {name}", xlabel="nm", ylabel="height (nm)" if j == 0 else "")
    for i, (charge, color) in enumerate((("all charge follows", "#8a8985"), ("half trapped", "#eda100"), ("all trapped", "#2a78d6"))):
        share = curves[key, i] = over_the_period(up[i, :, 0], up[i, :, 1], place[i])
        down = up[i, :, 0] & ~up[i, :, 1]
        print(f"   {charge:19s} share that switches by +10.5 V {down.mean():.2f}, varies by {np.ptp(share):.2f} over the lamella period; of the switched cells {(down & ~up[i, :, 2]).sum() / down.sum():.0%} are still down at +0.5 V")
        ax[2 + j].plot(degrees, share, "o-", lw=2, color=color, label=f"{charge}: {np.ptp(share):.2f}")
    ax[2 + j].set(title=name, xlabel="position in the lamella period (degrees)", xticks=[-180, -90, 0, 90, 180], ylim=(0, 0.75)); ax[2 + j].legend(frameon=False, fontsize=8.5, loc="lower center"); ax[2 + j].spines[["top", "right"]].set_visible(False)
ax[2].set_ylabel("share that switches by +10.5 V"); fig.colorbar(im, ax=ax[:2], label="$P_3$ / $P_s$", shrink=0.7)
plt.show()
if LIVE_FILM:
    t0 = time.time(); up_live, place = film_sweep(V2[:22], f=1.0)
    share = over_the_period(up_live[0], up_live[21], place)
    print(f"landscape 0, all charge trapped, computed again in {time.time() - t0:.0f} s: varies by {np.ptp(share):.2f}; cells that differ from the stored run at +10.5 V: {(up_live[21] != np.unpackbits(runs['unequal_up'][2, 0]).reshape(3, 128, 128)[1].astype(bool)).sum()} of {128 ** 2}")

# %% [markdown]
# **How to read it.** The numbers in the legends are the variation over one lamella period (largest minus smallest share). Position 0 is the middle of the lamella with the larger $P_3$. The vertical stripes in the cuts are the random landscape, which is the same at every depth.
#
# - **All charge trapped and different $P_3$:** the switched share varies by 0.20. The control with the same charge gives 0.07, and the film without trapped charge 0.05. So both conditions of the equation are needed. The lamella with the larger $P_3$ switches less, as the equation says.
# - **Size of the effect:** for this crystal the one-spot calculation of section 4 gives almost the same forward voltage in both lamellae. Neighbouring lamellae, depth and walls contribute in the film, so the equation explains when the effect appears and not how large it is.
# - **Half of the charge trapped:** the variation is not larger than in the control. The film does not separate the effect there.
# - **A price:** with all charge trapped most of the switched cells flip back before the bias returns to zero. The experiment does not show this, so a share of 1 cannot be the full description of the sample.
#
# **Against the data.** The measured forward voltage varies with the lamellae by 0.26 to 0.42 V, depending on how a switched pixel is counted (chance level 0.21 and 0.16 V, section 4 of `experiment_pzt.ipynb`). On the return the effect is present, but its sign depends on how the
# background of the frames under bias is corrected. So the data do not yet decide whether trapped charge is the cause.
#
# **Limits.** No calibrated time. Random crystal orientations in the 2D model. Wide domain walls. The memory term is a working description, not an identified mechanism.
