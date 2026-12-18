# Phase-field models of tip-driven switching in PZT: theory, equations and method

This document describes the phase-field part of our entry for Challenge 2.1, "Physics of Ferroelectric Domain Dynamics".
It covers two models that share the same energy and the same PZT constants:

| Model | What it is for | In the notebook |
|---|---|---|
| **2D vector model** | a plan view of the measured area, with the measured first domain map, the measured bias steps and a scanned tip | `Model2D`, sections 1 and 2 |
| **3D film model** | a piece of film resolved in depth, with a free surface and inclined twin walls | `Film3D`, sections 3 and 5 |

Both are in one short notebook, [`demo/phase_field_pzt.ipynb`](demo/phase_field_pzt.ipynb).

## Contents

1. [The idea in short](#1-the-idea-in-short)
2. [Conventions](#2-conventions)
3. [Free energy](#3-free-energy)
4. [Evolution equation and numerical scheme](#4-evolution-equation-and-numerical-scheme)
5. [The 2D model: tip, bias path, surface charge](#5-the-2d-model-tip-bias-path-surface-charge)
6. [The 3D film model](#6-the-3d-film-model)
7. [An equation for lamella-dependent switching](#7-an-equation-for-lamella-dependent-switching)
8. [How the phase-field part enters the pixel-based model](#8-how-the-phase-field-part-enters-the-pixel-based-model)
9. [Constants and setup values](#9-constants-and-setup-values)
10. [Method, step by step](#10-method-step-by-step)
11. [Verification](#11-verification)
12. [What the models give](#12-what-the-models-give)
13. [Limits](#13-limits)
14. [Run it](#14-run-it)
15. [References](#15-references)

---

## 1. The idea in short

The polarization vector $\mathbf P(\mathbf r,t)$ is the only unknown. It lowers a free energy made of four parts: the Landau energy of
the crystal, the cost of domain walls, the elastic energy and the electric energy. The tip adds an electric potential on
the surface. Domains then nucleate, grow and shrink without any rule for where a wall should be or how fast it should move.

The PZT constants are published values and are never adjusted. What we had to choose is the setup of the experiment: how deep the
film responds, the dead layer on its surface, the built-in bias, how long the tip acts, and how fast the surface charge follows.
These values were chosen on the first bias series (CC) and then kept. The other two series (DD and HH) were not used to choose them.

---

## 2. Conventions

| Symbol | Meaning | Unit |
|---|---|---|
| $\mathbf P=(P_1,P_2,P_3)$ | polarization in the sample frame; 3 is the surface normal, $P_3>0$ is **up** | C/m² |
| $P_s$ | spontaneous polarization, 0.499 C/m² for PZT 60/40 | C/m² |
| $V$ | tip bias; **positive bias writes down**, negative bias writes up | V |
| $\mathbf E=-\nabla\varphi$ | electric field | V/m |
| $\mathsf R$ | rotation from the crystal frame to the sample frame; one per grain | – |
| $\mathbf P^{c}=\mathsf R^{T}\mathbf P$ | polarization in the crystal frame | C/m² |
| $\sigma_s,\ \sigma_m$ | screening charge and memory term at the surface | C/m² |
| $\tau$ | time step in units of $1/(L\lvert a_1\rvert)$ | – |

Maps are stored as `img[y, x]` with $y=0$ at the bottom.

---

## 3. Free energy

$$
F[\mathbf P]=\int\Big[f_{\rm Landau}(\mathbf P)+f_{\rm grad}(\nabla\mathbf P)+f_{\rm elastic}(\mathbf P,\boldsymbol\varepsilon)+f_{\rm electric}(\mathbf P,\mathbf E)\Big] dV
\tag{1}
$$

### 3.1 Landau energy

Sixth-order polynomial in the crystal frame (superscript $c$ left out):

$$
\begin{aligned}
f_{\rm Landau}={}&a_1 (P_1^2+P_2^2+P_3^2)+a_{11} (P_1^4+P_2^4+P_3^4)+a_{12} (P_1^2P_2^2+P_2^2P_3^2+P_1^2P_3^2)\cr
&+a_{111} (P_1^6+P_2^6+P_3^6)+a_{112}\big[P_1^4(P_2^2+P_3^2)+P_2^4(P_1^2+P_3^2)+P_3^4(P_1^2+P_2^2)\big]+a_{123} P_1^2P_2^2P_3^2
\end{aligned}
\tag{2}
$$

For PZT 60/40 the lowest energy is along the eight $\langle111\rangle$ directions (rhombohedral side), with $P_s=0.499$ C/m² and a well depth of
10.5 MJ/m³. A twin wall can therefore separate variants that differ by 71°, 109° or 180°.

**Random landscape (2D model).** Real grains are not uniform, so $a_1$ is multiplied by a fixed random map and a built-in bias is added:

$$
a_1 \to a_1 \max\big(1+s_e \xi_e+s_p \xi_p, 0.05\big),\qquad
f_{\rm bias}=-E_b(\mathbf r) P_3,\qquad E_b(\mathbf r)=\frac{V_b+s_V \xi_V(\mathbf r)}{D}
\tag{3}
$$

$\xi_e,\xi_V$ are smooth random maps and $\xi_p$ is a fine one, each with mean 0 and standard deviation 1. They are Gaussian-filtered noise with filter widths of 150 nm for
the smooth maps and 0.7 cells for the fine one. $V_b<0$ favours down. $D$ is the depth over which the film responds.

### 3.2 Gradient energy (domain walls)

$$
f_{\rm grad}=\tfrac12 g \lvert\nabla\mathbf P\rvert^2,\qquad g=2\lvert a_1\rvert w^2
\tag{4}
$$

$w$ sets the wall width. For a plain fourth-order double well the profile is $P=P_s\tanh\big(x/(\sqrt2 w)\big)$. We set $w$ to one grid cell, so the wall is resolved
but **wider than a real wall**: the cells are 31 nm (CC, DD), 39 nm (HH) and 7.8 nm (film), and a real wall is a few nm or less wide. The wall energy grows in proportion to $w$,
so it is too large as well.

### 3.3 Elastic energy

The polarization strains the crystal. The stress-free strain (electrostriction) is

$$
\varepsilon^0_{ij}=Q_{ijkl}P_kP_l:\qquad
\varepsilon^0_{11}=Q_{11}P_1^2+Q_{12}(P_2^2+P_3^2),\qquad \varepsilon^0_{12}=\tfrac12 Q_{44}P_1P_2,\ \ldots
\tag{5}
$$

with $Q_{44}$ in the engineering convention. The energy is paid by the difference between the actual strain and this one:

$$
f_{\rm elastic}=\tfrac12 C_{ijkl} (\varepsilon_{ij}-\varepsilon^0_{ij})(\varepsilon_{kl}-\varepsilon^0_{kl})
\tag{6}
$$

The stiffness is isotropic, from the Voigt average of the cubic constants:

$$
\mu=\tfrac15(c_{11}-c_{12}+3c_{44}),\qquad \lambda=\tfrac15(c_{11}+4c_{12}-2c_{44})
\tag{7}
$$

which gives $\mu=41.5$ GPa and $\lambda=83.5$ GPa. Mechanical equilibrium, $\partial_j\sigma_{ij}=0$, is solved at every step. In the 2D model this is Khachaturyan's solution in
Fourier space. With $\mathbf n=\mathbf k/\lvert\mathbf k\rvert$, $k_3=0$ and $\sigma^0_{ij}=C_{ijkl}\varepsilon^0_{kl}$,

$$
\hat v_i=\frac1\mu\Big[\delta_{ij}-\frac{\lambda+\mu}{\lambda+2\mu} n_in_j\Big]\hat\sigma^0_{jl} n_l,\qquad
\delta\hat\varepsilon_{ij}=\tfrac12\big(n_i\hat v_j+n_j\hat v_i\big),\qquad
\boldsymbol\varepsilon=\langle\boldsymbol\varepsilon^0\rangle+\delta\boldsymbol\varepsilon
\tag{8}
$$

The mean strain equals the mean stress-free strain, so the imaged area carries no average stress. The force on the polarization is
$\partial f_{\rm elastic}/\partial P_l=-2 \sigma_{ij}Q_{ijkl}P_k$. Walls between variants whose strains fit together cost no elastic energy; the others do.

### 3.4 Electric energy

$$
\nabla\cdot\big(-\varepsilon_0\varepsilon_b\nabla\varphi+\mathbf P\big)=\rho_{\rm free},\qquad
\frac{\partial f_{\rm electric}}{\partial\mathbf P}=-\mathbf E
\tag{9}
$$

$\varepsilon_b=7$ is the background permittivity; the rest of the dielectric response comes from $\mathbf P$ itself. Three sources create the field:

- **the tip potential** on the surface,
- **bound charge**, $-\nabla\cdot\mathbf P$ in the film and $P_3$ at its top face,
- **free charge at the surface**, which screens the bound charge (section 5.3).

A thin non-ferroelectric **dead layer** (thickness $d$, permittivity $\varepsilon_d$) lies between the surface and the ferroelectric. It acts as a capacitor in series:

$$
C_d=\frac{\varepsilon_0\varepsilon_d}{d}=0.0763\ \mathrm{F/m^2},\qquad \frac{P_s}{C_d}=6.5\ \mathrm V
\tag{10}
$$

So an unscreened polarization $P_s$ would put 6.5 V across the dead layer. This is why the screening charge matters so much.

---

## 4. Evolution equation and numerical scheme

Time-dependent Ginzburg–Landau equation:

$$
\boxed{ \frac{\partial\mathbf P}{\partial t}=-L \frac{\delta F}{\delta\mathbf P}
=-L\Big[\frac{\partial f_{\rm Landau}}{\partial\mathbf P}-g \nabla^2\mathbf P+\frac{\partial f_{\rm elastic}}{\partial\mathbf P}-E_b \hat{\mathbf z}-\mathbf E\Big] }
\tag{11}
$$

$L$ is not known for this sample, so time is counted in units of $1/(L\lvert a_1\rvert)$. **The models have no calibrated time in seconds.**

The stiff linear terms (gradient, electric field of $\mathbf P$) are treated implicitly in Fourier space and the rest explicitly. A stabilizer $S$ keeps the
step stable. For each wave vector $\mathbf k$:

$$
\Big[\Big(1+\tau S+\tau\frac{g k^2}{\lvert a_1\rvert}\Big)\mathsf I-\frac{\tau}{\lvert a_1\rvert}\mathsf M(\mathbf k)\Big]\hat{\mathbf P}^{ n+1}
=(1+\tau S) \hat{\mathbf P}^{ n}-\frac{\tau}{\lvert a_1\rvert}\Big[\widehat{\frac{\partial f_{\rm Landau}}{\partial\mathbf P}}+\widehat{\frac{\partial f_{\rm elastic}}{\partial\mathbf P}}-\hat E_b\hat{\mathbf z}-\hat{\mathbf E}_{\rm ext}\Big]
\tag{12}
$$

$\mathsf M(\mathbf k)$ is the 3 × 3 matrix that turns $\hat{\mathbf P}$ into its own depolarizing field, and $\hat{\mathbf E}_{\rm ext}$ is the field of the tip and of the surface charge.

**Note on the stabilizer.** $S$ slows the evolution down. A nominal time $t$ advances the system by about $t/(1+\tau S)$. With our values ($\tau=0.367$, $S=8$) a nominal dwell
of 2.20 is a true dwell of **0.56**. Changing `tau_max` or `stab` therefore changes the dwell, and not only the accuracy.

---

## 5. The 2D model: tip, bias path, surface charge

### 5.1 Geometry

The polarization is uniform through a depth $D$, so the unknowns live on the image grid. Below the film is a grounded plane; above it are the dead layer and the tip.

```
        tip potential  φ(x, y) = V · exp[ -(y - y_b)² / (2 w_t²) ]
   ───────────────────────────────────────────────  surface
     dead layer      thickness d,  permittivity ε_d
   ═══════════════════════════════════════════════  σ_s + σ_m   (free charge)
     ferroelectric   thickness D,  P(x, y) uniform in depth
   ───────────────────────────────────────────────  φ = 0      (grounded)
```

### 5.2 Electric field per Fourier mode

With bound charge $\hat\rho=-i(k_x\hat P_1+k_y\hat P_2)$ in the layer, total sheet charge $\hat\sigma=\hat P_3+\hat\sigma_s+\hat\sigma_m$ at its top, $c=\hat\rho/(\varepsilon_0\varepsilon_bk^2)$ and
$\theta=\tanh(kD/2)$, the potential at the top of the ferroelectric is

$$
\hat\varphi_\ell=\frac{\hat\sigma/(\varepsilon_0k)+\varepsilon_d \hat\varphi_{\rm tip}/\sinh(kd)+\varepsilon_b c \theta}{\varepsilon_d\coth(kd)+\varepsilon_b\coth(kD)}
\tag{13}
$$

and the field averaged over the depth, which acts on $\mathbf P$, is

$$
\bar\varphi=\hat\varphi_\ell \frac{\theta}{kD}+c\Big(1-\frac{2\theta}{kD}\Big),\qquad
\hat{\mathbf E}=\big(-ik_x\bar\varphi, -ik_y\bar\varphi, -\hat\varphi_\ell/D\big)
\tag{14}
$$

For $k=0$ this reduces to the series capacitor
$\varphi_\ell=\big(\sigma/\varepsilon_0+\varepsilon_d\varphi_{\rm tip}/d\big)\big/\big(\varepsilon_b/D+\varepsilon_d/d\big)$.

### 5.3 Screening charge and memory term

**Screening charge.** Mobile charge at the surface compensates the bound charge of the domains, but with a delay:

$$
\frac{d\sigma_s}{dt}=-\frac{\sigma_s+P_3}{\tau_{\rm scr}},\qquad \sigma_s(0)=-P_3(0)
\tag{15}
$$

Without it the starting domain map is not stable. A freshly switched place still feels the charge of its old state, which pushes it back until the charge has followed. This gives the model its
gradual growth under repeated bias. $\tau_{\rm scr}$ is counted in **frames** (0.64), see the limits.

**Memory term.** Places that stayed up under negative bias remember the largest negative bias since they last switched:

$$
\sigma_m=-\beta C_s\max\lvert\varphi_{\rm tip}\rvert,\qquad C_s=\varepsilon_0\Big(\frac{\varepsilon_b}{D}+\frac{\varepsilon_d}{d}\Big),\qquad \beta=1
\tag{16}
$$

and the term is reset to zero when the place switches. It is written like a charge, but its size (1.5 to 3 $P_s$) is far too large for a real surface charge. **Read it as a
memory field of unknown origin.** The data need such a memory: places written and erased once wait for a much higher bias the second time.

### 5.4 Scanned tip and bias path

- The tip is a stripe along the fast-scan direction ($x$) with Gaussian width $w_t=80$ nm. It moves down the image in strips of four rows, 125 nm (CC, DD) or 156 nm (HH) at a time.
- For every frame the bias is the measured one. On each strip the tip rests for the dwell time (6 steps in CC and DD, 15 in HH, where each line was scanned more slowly).
- Each strip is recorded right after the tip has passed, like the real image. The recorded quantity is the sign of $P_3$.

One CC or DD frame is 32 strips × 6 = 192 steps, and one HH frame is 64 strips × 15 = 960 steps.

### 5.5 Starting state

1. The measured first frame says where the film is up or down.
2. Every grain gets one crystal orientation. The grain boundaries are drawn by hand on the topography; the **orientations are not measured**, so they are random rotations and every result is run
   for several draws.
3. Each cell takes the easy direction of its grain with the largest out-of-plane part of the measured sign.
4. The state relaxes for 200 steps without bias. Then the screening charge is set to $-P_3$.

---

## 6. The 3D film model

The 2D model cannot hold twin lamellae: its walls are vertical by construction, and the neutral, strain-free walls of same-sign lamellae are inclined. The film model resolves the depth.

**Geometry.** Periodic in $x,y$; $n_z$ layers in $z$. Standard film: 1 µm × 1 µm × 250 nm, 128 × 128 × 32 cells of 7.8 nm, one crystal.

**Electric boundary conditions.** Grounded bottom, $\varphi(z=0)=0$. At the top face $h$ the film meets the dead layer, the tip and the surface charge:

$$
\varepsilon_0\varepsilon_b \partial_z\varphi\big|_{h}=P_3(h)+\sigma_s+C_d \big[V_{\rm tip}(x,y)-\varphi(h)\big]
\tag{17}
$$

**Mechanical boundary conditions.** The top is free, $\sigma_{i3}=0$. The bottom is held, $\mathbf u=0$. The mean in-plane strain is held at a given value (a grain held by
its neighbours) or left free.

**Surface charge.** As in eq. (15). Optionally a share $f$ of the starting charge is trapped and only the rest follows:

$$
\sigma_s \to -f P_3^{0}(x,y)-(1-f) P_3(x,y,h)
\tag{18}
$$

**Numerics.** Fourier transform in $x,y$; cosine transform in $z$ for the gradient term (no flux through the faces); Poisson's equation and mechanical equilibrium are solved exactly for
every in-plane mode with matrices that are factorized once. The step is the increment form of eq. (12).

**Twin lamellae.** The film starts with two rhombohedral variants, $[111]$ and $[1\bar11]$, both up, in lamellae of 125 nm (period 250 nm) on their neutral compatible wall $(101)$, which lies at 45° to the
surface and settles at about 57°. With the crystal axes along the film, both lamellae have the same $P_3$. Turning the crystal by 14.5° makes them unequal.

**Tip.** Any potential map can be put on the top surface: a uniform electrode, the scanned stripe of the 2D model, or a round tip
$V\exp[-r^2/(2w_t^2)]$ that stays in place or moves along a line.

---

## 7. An equation for lamella-dependent switching

This is a one-dimensional estimate that explains what the film runs show. A film under a dead layer sees the voltage

$$
V_{\rm eff}=V_{\rm tip}+\frac{P_3+\sigma_s}{C_d}
\tag{19}
$$

If a share $f$ of the screening charge stays trapped at the value of the starting state $P_3^0(x)$ and the rest follows the polarization, then $\sigma_s=-fP_3^0-(1-f)P_3$ and

$$
V_{\rm eff}(x)=V_{\rm tip}+\frac{f}{C_d} \big[P_3(x)-P_3^0(x)\big]
\tag{20}
$$

The trapped charge acts as a built-in bias with the pattern of the lamellae. Let $V_c$ be the switching voltage without trapped charge, and $\eta$ the polarization at which the state becomes
unstable divided by its remanent value (0.58 for a simple double well). The two switching voltages are

$$
\boxed{ V_+(x)=V_c+(1-\eta) \frac{f P_3^0(x)}{C_d},\qquad V_-(x)=-V_c+(1+\eta) \frac{f P_3^0(x)}{C_d} }
\tag{21}
$$

**What it says**

1. $V_+$ and $V_-$ move the same way from lamella to lamella: the loop shifts, it does not widen.
2. The return voltage $V_-$ moves more than the forward voltage $V_+$.
3. The shift grows with the trapped share and with the difference of $P_3^0$ between the lamellae.
4. The pattern survives even if the twin lamellae themselves are erased.

**Where it fails.** Eq. (21) assumes that $P_3$ simply changes sign. If the polarization turns by 71° instead, a strong lamella can land in a state with a small $P_3$ and a weak lamella in one with a large $P_3$. The total change
of $P_3$ is then the same in both, and so is the return voltage. The notebook shows one crystal orientation where the equation works in direction and one where it fails for this reason.

**How good it is.** Solved with the full Landau energy instead of the simple well, the difference between two lamellae is 2.3 V ($V_+$) and 4.8 V ($V_-$) per $P_s$ of
difference at $f=1$, where eq. (21) gives 2.8 V and 10.3 V. Use eq. (21) for the explanation and not for numbers. Lamellae with unequal $P_3$ already differ in $V_+$ by 1.4 V per $P_s$ **without** any trapped charge, so a
forward difference alone is no evidence for trapped charge.

**Status against the data.** The forward switching voltage varies with the lamellae by 0.42 V (0.16 V expected by chance). With a looser threshold for a switched pixel it is 0.26 V (0.21 V by chance). On the return the lamella effect is present too, but its sign depends on
how the background of the frames under bias is corrected. So the data do not yet decide whether trapped charge is the cause.

---

## 8. How the phase-field part enters the pixel-based model

The experiment-only side of the project predicts, pixel by pixel, the probability $p_k$ that a pixel switches at step $k$. The phase-field part enters in three places:

$$
p_k(\mathbf x)=\mathrm{sig}\Big[w_0+w_n n_k(\mathbf x)+w_V\big(V_k-V_g-\Delta V_{\rm lam}(\mathbf x)\big)+\mathbf w_h\cdot\mathbf h_k(\mathbf x)+w_{\rm PF} s^{\rm PF}_k(\mathbf x)\Big],\qquad \mathbf x\in C_k
\tag{22}
$$

$$
C_k=\lbrace \text{within 2 pixels of a wall}\rbrace \cup\lbrace \text{switched in the phase-field run}\rbrace 
\tag{23}
$$

Here $\mathrm{sig}(u)=1/(1+e^{-u})$, $n_k$ is the number of switched neighbours, $V_g$ the threshold of the grain and $\mathbf h_k$ the other image features. The phase-field entries are

1. the **lamella term** $\Delta V_{\rm lam}=A\cos(\phi_{\rm lam}-\phi_0)$, with separate amplitudes $A$ for the forward and the return sweep,
2. the **phase-field state** $s^{\rm PF}_k$ as a feature,
3. the places switched in the phase-field run as **extra start sites**.

---

## 9. Constants and setup values

### 9.1 Published constants, PZT 60/40 at 300 K (never adjusted)

| Landau | Value | Electrostriction, elasticity | Value |
|---|---|---|---|
| $a_1$ | −7.904 × 10⁷ m/F | $Q_{11}$ | 0.0726 m⁴/C² |
| $a_{11}$ | 1.369 × 10⁸ m⁵/(C²F) | $Q_{12}$ | −0.02708 m⁴/C² |
| $a_{12}$ | 2.391 × 10⁸ m⁵/(C²F) | $Q_{44}$ (engineering) | 0.06293 m⁴/C² |
| $a_{111}$ | 2.713 × 10⁸ m⁹/(C⁴F) | $s_{11}$ | 8.8 × 10⁻¹² m²/N |
| $a_{112}$ | 1.213 × 10⁹ m⁹/(C⁴F) | $s_{12}$ | −2.9 × 10⁻¹² m²/N |
| $a_{123}$ | −5.690 × 10⁹ m⁹/(C⁴F) | $s_{44}$ | 24.6 × 10⁻¹² m²/N |

Source: Haun et al. [1], as tabulated in [2]. The composition of the sample is not stated in the dataset; 60/40 is our assumption. Other compositions were run as a check (section 12).

### 9.2 Setup values (chosen on the CC series, then kept)

| Setup value | Symbol | Value |
|---|---|---|
| Depth that responds | $D$ | 262 nm |
| Dead layer, at permittivity $\varepsilon_d=10$ | $d$ | 1.16 nm |
| Mean built-in bias | $V_b$ | −1.53 V |
| Spread of the built-in bias | $s_V$ | 2.46 V |
| Smooth spread of $a_1$ | $s_e$ | 0.30 |
| Nominal tip dwell per strip (true dwell 0.56) | $t_{\rm pass}$ | 2.20 |
| Screening time | $\tau_{\rm scr}$ | 0.64 frames |

### 9.3 Fixed by hand

| Value | | Value | |
|---|---|---|---|
| Tip width $w_t$ | 80 nm (Gaussian) | Fine spread of $a_1$, $s_p$ | 0.30 |
| Wall parameter $w$ | 1 cell | Correlation length of the smooth maps | 300 nm (filter width 150 nm) |
| Background permittivity $\varepsilon_b$ | 7 | Memory strength $\beta$ | 1 |
| Stabilizer $S$ | 8 | Largest step | 0.4 |

---

## 10. Method, step by step

1. **Read the data.** Public dataset [3]: series CC (4 µm, 81 frames, ±10 V), DD (same area, 80 frames, ±20 V) and HH (another area, 10 µm, 39 frames, up to +11.5 V).
2. **First domain map.** The sign of the first frame gives up and down. Cells are 31 nm (128 × 128) for CC and DD and 39 nm (256 × 256) for HH.
3. **Grains.** Boundaries are drawn by hand on the topography. Orientations are random; five or ten draws.
4. **Relax** for 200 steps without bias and set the screening charge.
5. **Apply the measured bias path** with the scanned tip, frame by frame.
6. **Record** the sign of $P_3$ behind the tip.
7. **Choose the setup values on CC only.** The quantity compared is the share of the area that has switched at each bias, for the whole image and for three regions, in the sweep up, the sweep down and the return to
   zero. Two small extra terms compare how many pixels switch per frame and how strongly switching follows the lamellae. The search is a simplex search with about 150 runs.
8. **Predict DD and HH** with the same values. For HH only the dwell is scaled by the measured line time.
9. **Film runs** use the same dead layer, time step and screening. Each starts from relaxed twin lamellae, and the controls use equal lamellae, one single variant, or no voltage.
10. **Lamella test.** Switching is sorted by position in the lamella period. The range over the period is compared with the same analysis after rotating the stripe pattern by random angles (the
    chance level).

---

## 11. Verification

| Part | Compared with | Result |
|---|---|---|
| PZT constants | the published table [2] | all equal |
| Poisson solver (2D) | independent finite-volume solution | within 1.5 × 10⁻⁶ |
| Elastic solver (2D), flat twins | exact laminate formula, five wall types | exact |
| Elastic solver (2D), random field | independent full-tensor solution | energy 6 × 10⁻⁸, force 1 × 10⁻⁷ |
| Forces of the film model | numerical derivative of the energy | within 2 × 10⁻⁶ |
| Time step, 2D | step divided by 2, 4 and 8 at equal true dwell | about 1 % of the recorded cells change at most |
| Time step, film with a +10 V tip | step divided by 2 | written width +5 % at the surface, +12 % deeper |
| Notebook, 2D model | a second, separately written program, first CC bias cycle and the HH run | 0 of 1,327,104 and 0 of 2,555,904 cells differ |
| Notebook, 3D film | the same second program, 30 steps with a tip | within 2 × 10⁻⁷ of $P_s$ |
| Notebook, 3D film, bias sweep of section 12.2 | two of the stored runs computed again | 0 and 11 of 360,448 recorded signs differ |
| Other computers | laptop and Linux cluster | stored run reproduced bit for bit |

**Known numerical limit:** with a static 80 nm tip at +12 V the film shows a ripple in the polarization under the tip, which is a time-step error (it disappears at half the step). It is absent at +10 V and in the scanned film
runs we checked up to 20.5 V.

---

## 12. What the models give

### 12.1 2D model: how much switches

Error of the switched share (root mean square over the sweep):

| | CC, used for the setup | DD, sweep down | DD, sweep up | HH |
|---|---|---|---|---|
| Median of five orientation draws | see note | 0.149 | 0.113 | 0.061 |

*Note: CC was used to choose the setup values, with a combined score of several terms (step 7) that cannot be compared with the other columns.*

- **HH is predicted well, with a condition.** The value assumes that the surface charge relaxes per **frame**, as if the scanning tip exchanged it. If it relaxes per **second** instead, the error is 0.115 (median of ten draws,
  against 0.058 for ten draws with the delay counted in frames).
- **Forward sweep:** 45 to 49 % of the up area switches by +10.5 V; the data show 58 %.
- **Return:** 27 to 60 % switches back, depending on the orientation draw; the data show 33 %.
- **Memory of the first loop:** of the places that switched forward and back in the first loop, 3 % switch again below its largest bias (median of five draws, 2 to 5 %). Without the memory term it is 97 %. The measurement gives 0.6 % (section 2 of the
  notebook).
- **Aging:** in HH the area that switches at +8.5 V falls from 0.5 to 0.1 % of the image over five visits (median of five draws), measured 1.0 to 0.4 %.
- **Not reproduced:** which places switch, the grain that does not switch at all, and the 17 % of the return that starts as new domains. Above ±10 V the model switches too little.
- **Composition:** the tetragonal side (40/60) describes CC and HH worse. This is a statement about the model and not an identification of the phase.

### 12.2 3D film: twin lamellae and switching

- With the in-plane strain held, films poled up form **two up variants on inclined walls**. Both lamellae show the same $P_3$ at the surface, as the measured first frame does.
- **With the random landscape on, the surface charge decides whether switching follows the lamellae** (section 5 of the notebook). The share of cells that switch in the first sweep varies over the lamella period by

| Screening charge | Lamellae with different $P_3$ | Equal lamellae (control) |
|---|---|---|
| all follows the polarization | 0.05 | 0.05 |
| half trapped | 0.07 | 0.09 |
| all trapped | **0.20** | 0.07 |

- With all charge trapped about three quarters of the switched cells flip back before zero bias, which is not what is measured. With half of it trapped the variation does not exceed the control.

### 12.3 3D film: writing with a tip

![Writing with a round tip in the 3D film](figures/film_tip.png)

Round tip (80 nm Gaussian width, 188 nm full width at half maximum), film with equal lamellae, no random landscape, 600 steps of writing, then zero bias (in the notebook: `write_domain(volts, n=128, tip=80e-9, write=600)`):

| Tip voltage | Width at the surface | Width at the bottom, 250 nm deep |
|---|---|---|
| +4 V | 213 nm | not reached (164 nm deep) |
| +6 V | 271 nm | 156 nm |
| +8 V | 307 nm | 222 nm |
| +10 V | 331 nm | 263 nm |
| +12 V | 351 nm | 295 nm |

- −10 V writes nothing, because the film is already up.
- Inside the spot mostly $P_3$ alone reverses (71° switching).
- All written domains shrink and vanish at zero bias. This film has no defects and its walls are too wide, so this is **not** a prediction of retention.

---

## 13. Limits

- **No calibrated time.** Only the order of events and the ratio of dwell times have a meaning.
- **Clock of the surface charge.** Frames or seconds is an assumption, and the HH result depends on it.
- **Wide walls.** The walls are one cell wide, much wider than real ones, so wall energies and shrinking forces are too large.
- **One depth in 2D.** The 2D model holds no lamellae. All lamella results come from the film model.
- **Unknown crystal orientations.** They are drawn at random; single maps should not be read in detail.
- **How much, not where.** The random landscape is not the real one. The local strength of the sample is not known to the model.
- **The memory term** is a working description and not an identified mechanism.
- **Film runs** use one crystal, a 1 µm box and lamellae placed by hand. The trapped share is an input and not a result.
- **One signal.** The data contain only the vertical signal under bias. Lateral signal or crystal orientation maps would settle most of the open points.

---

## 14. Run it

**The notebook holds both models in one file:** [`demo/phase_field_pzt.ipynb`](demo/phase_field_pzt.ipynb), also as a plain script, `demo/phase_field_pzt.py`. It needs only numpy, scipy and matplotlib and the data files
`demo/first_frame_HH.npz` and `demo/stored_runs.npz` beside it. It runs in about one and a half minutes on a laptop.

| Part | What it does |
|---|---|
| From frame 0 to the start | how amplitude and phase of the first HH frame become a polarization vector in every cell, step by step |
| 2D model | the 39 frames of the measured 10 µm area (HH, +1 to +11.5 V), measured and modelled maps side by side. Three frames are computed, the others are read from a stored run of the same code; `LIVE = 39` computes all of them in about 3.5 minutes |
| Memory of the first loop | two bias loops on area CC, five draws with and without the memory term, from stored runs; `LIVE_MEMORY = True` computes the first draw |
| 3D film with a tip | a round tip at +10 V writes a domain through a 250 nm film, then the bias is turned off |
| Switching voltage | derivation of eq. (21) and its check with the full Landau energy, for two crystals and for 80 random ones |
| Bias sweep of the film | the test of eq. (21) with lamellae and trapped charge, from 18 stored runs; `LIVE_FILM = True` computes one of them in about seven minutes |

---

## 15. References

1. M. J. Haun, E. Furman, S. J. Jang, L. E. Cross, *Thermodynamic theory of the lead zirconate-titanate solid solution system, part I: Phenomenology*, Ferroelectrics **99**, 13–25 (1989).
2. Tabulated PZT constants: arXiv:2011.07264, Table AI.
3. Challenge dataset: Zenodo, DOI 10.5281/zenodo.23320090.
4. A. G. Khachaturyan, *Theory of Structural Transformations in Solids*, Wiley (1983).
5. L. Q. Chen, J. Shen, *Applications of semi-implicit Fourier-spectral method to phase field equations*, Comput. Phys. Commun. **108**, 147–158 (1998).
6. Y. L. Li, S. Y. Hu, Z. K. Liu, L. Q. Chen, *Effect of substrate constraint on the stability and evolution of ferroelectric domain structures in thin films*, Acta Mater. **50**, 395–411 (2002).
7. L.-Q. Chen, *Phase-field method of phase transitions/domain structures in ferroelectric thin films: A review*, J. Am. Ceram. Soc. **91**, 1835–1844 (2008).
