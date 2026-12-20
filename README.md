# Car-following models with delay: convective and absolute instability

Code and data for the paper *Reaction time and the direction of stop-and-go waves: convective and absolute
instability of car-following models with delay* (manuscript in preparation for Physica A).

In dense traffic, small speed perturbations can grow as they pass from car to car (string instability).
Seen from a fixed point on the road, a growing wave packet can do one of three things:

- it drifts upstream and leaves the observer undisturbed: **convective upstream instability (cuu)**;
- it grows at the observer: **absolute instability (au)**;
- it drifts downstream: **convective downstream instability (cdu)**.

Detector data point to cuu. Criteria for this classification existed only for car-following models
without reaction time. This repository extends them to models with driver reaction time, written as
lattice delay differential equations. It contains the classifier, the simulator, the parameter sweeps,
and the scripts that draw every figure and recompute every table of the paper.

![Fig. 1](figures/fig1_spacetime.png)

**Fig. 1.** Linearised optimal velocity model on an open lane after a velocity kick of 10⁻⁶ to one car.
The plot shows the speed perturbation at each car's position on the road; the dashed line is a fixed
observer. Rows are models A, B and C with τ = 0.3. Columns are cuu, au and cdu, with the road-frame
growth rate G(c) of each case.

---

## Contents

1. [Models](#models)
2. [Method](#method)
3. [Results](#results)
4. [Physical units](#physical-units)
5. [Validation](#validation)
6. [Repository and how to run](#repository-and-how-to-run)
7. [References](#references)

---

## Models

Vehicle *j* follows vehicle *j−1* with headway $h_j = x_{j-1} - x_j$. We use the optimal velocity model
(OVM) with two constant delays:

$$\ddot x_j(t) = a\big[V\big(h_j(t-\tau_h)\big) - \dot x_j(t-\tau_v)\big],\qquad V(h)=\tanh(h-2)+\tanh 2 .$$

Here $a$ is the sensitivity, $\tau_h$ the delay in perceiving the headway and $\tau_v$ the delay in
reacting to the vehicle's own speed. There are three placements of the delay:

| Model | Delays | Meaning |
|---|---|---|
| A | $\tau_h=\tau$, $\tau_v=0$ | delayed perception of the gap |
| B | $\tau_h=\tau_v=\tau$ | uniform reaction time |
| C | $\tau_h=0$, $\tau_v=\tau$ | delayed own-speed reaction |

Linearising about uniform flow with spacing $h_e$ and $\beta=V'(h_e)$ gives the characteristic function

$$\chi(\lambda,\xi)=\lambda^2+a\lambda e^{-\lambda\tau_v}+a\beta e^{-\lambda\tau_h}\big(1-e^{-i\xi}\big),$$

where $\xi$ is the phase shift from car to car. With delay, $\chi$ has infinitely many roots for each $\xi$.
A fixed road point is passed by vehicles at the rate $c = v_e/h_e$.

`gen_model.py` also handles general models $\ddot x = F(h,v,\dot h)$ with three delays, including the
intelligent driver model (IDM).

## Method

The growth rate along the ray $j = wt$ is computed with exponential weights instead of by tracking
saddle points. With delay, saddle points collide, and continuation can jump to a wrong branch.
Some text.

$$
S(\eta)=\max_{\xi}\ \operatorname{Re}\lambda_{\max}(\xi+i\eta),\qquad
G(w)=\min_{\eta}\big[S(\eta)-\eta w\big]
$$

The flow is **au** if $G(c)>0$. Otherwise it is **cuu** if the minimiser $\eta^\ast<0$ and **cdu** if
$\eta^\ast>0$. The paper proves the following:

- $G(w)$ is always an upper bound for the growth along the ray.
- $S$ is convex, so the minimisation over $\eta$ has no spurious local minima.
- Under two non-degeneracy conditions, $G(w)$ is the exact growth rate and identifies the pinching saddle.
  The conditions are an isolated simple dominant root (P1) and a non-degenerate maximum (P2).
  We checked both at all 707 string-unstable points of an 18 × 18 grid for each model.

Rightmost roots come from a Chebyshev collocation of the generator (N = 14 nodes), followed by Newton
refinement. One classification takes 0.02–1.3 s.

![Fig. 2](figures/fig2_method.png)

**Fig. 2.** Spectra in the optimally weighted space for the nine cases of Fig. 1. The rightmost point
(×) is the pinched branch point, at $\operatorname{Re}\lambda - \eta^\ast c = G(c)$. Last column: the
saddle of each model's au case.

## Results

### Long waves depend only on the difference of the two delays

The long-wave branch is $\lambda(\xi)=-i\beta\xi-c_2\xi^2+O(\xi^3)$ with
$c_2=\beta/2-\beta^2/a-\beta^2(\tau_h-\tau_v)$, so long waves are stable if and only if

$$\beta<\frac{a}{2\big(1+a(\tau_h-\tau_v)\big)} .$$

A delay of the gap destabilises long waves, a delay of the own speed stabilises them, and equal delays
cancel. The same holds for every model $\ddot x = F(h,v,\dot h)$:

$$\tfrac12F_v^2+F_r|F_v|-F_h\big(1+|F_v|(\tau_h-\tau_v)\big)>0 .$$

The delay of the relative speed does not enter at all.

![Fig. 3](figures/fig3_planes.png)

**Fig. 3.** Instability classes over headway $h_e$ and sensitivity $a$. (a) Without delay. (b) Model A,
τ = 0.5: the au region doubles. (c) Model B, τ = 0.5: the long-wave threshold is unchanged, but a
short-wave instability appears above it. (d) Model C, τ = 0.5: the unstable region shrinks, apart from
a short-wave au region at large $a$.

**Table 1.** Number of grid points in each class (56 × 40 grid, $h_e\in[0.5,4]$, $a\in[0.05,2.5]$).

| Case | stable | cuu | au | cdu | locally unstable |
|---|---:|---:|---:|---:|---:|
| τ = 0 | 1316 | 230 | 434 | 260 | 0 |
| A, τ = 0.25 | 984 | 239 | 694 | 323 | 0 |
| A, τ = 0.5 | 803 | 127 | 873 | 437 | 0 |
| B, τ = 0.25 | 1316 | 185 | 464 | 275 | 0 |
| B, τ = 0.5 | 955 | 49 | 846 | 315 | 75 |
| C, τ = 0.25 | 1552 | 131 | 329 | 228 | 0 |
| C, τ = 0.5 | 1356 | 70 | 573 | 217 | 24 |

In model A the au region grows from 434 to 873 points as τ goes from 0 to 0.5. In model C a short delay
works the other way: at τ = 0.25 the stable region grows from 1316 to 1552 points.

### Short-wave instability starts convective and turns absolute

With delay, string stability can be lost at a finite wavenumber, which the long-wave criterion cannot
detect. A marginal mode $\lambda=i\omega$ exists for real $\xi$ if and only if

$$f(\omega)=1+\frac{\omega^2}{a^2}-\frac{2\beta}{a}\cos(\omega\tau_h)-\frac{2\beta\sin(\omega\delta)}{\omega}-\frac{2\omega}{a}\sin(\omega\tau_v)=0,\qquad \delta=\tau_h-\tau_v .$$

At onset the instability is cuu. It turns au after a window $\Delta\tau$, which the paper predicts
asymptotically.

![Fig. 4](figures/fig4_onset.png)

**Fig. 4.** Onset of string instability as τ increases at $h_e = 2$. (a–c) Largest growth rate per
wavenumber just before, at and after the onset. In model A growth starts at long waves; in models B and C
it starts at a finite wavenumber. (d–f) Temporal growth rate and growth at a fixed road point: in all
three models the flow is first cuu (blue), then au (red).

**Table 2.** Short-wave onset at $h_e = 2$ ($\beta = 1$, $c = 0.482$). The last two columns are in physical
time ($T_0 = 0.97$ s).

| Model | $a$ | $\tau^\ast$ | $\xi^\ast$ | $w_g$ | Δτ computed | Δτ predicted | $\tau^\ast T_0$ (s) | Δτ $T_0$ (ms) |
|---|---|---|---|---|---|---|---|---|
| B | 2.05 | 0.3155 | 4.715 | 0.869 | 0.0285 | 0.0697 | 0.307 | 27.8 |
| B | 2.30 | 0.3262 | 3.909 | 0.744 | 0.0115 | 0.0145 | 0.317 | 11.2 |
| B | 2.50 | 0.3220 | 3.639 | 0.702 | 0.0075 | 0.0084 | 0.313 | 7.3 |
| C | 1.20 | 0.5522 | 4.546 | 0.618 | 0.0062 | 0.0064 | 0.537 | 6.0 |
| C | 1.50 | 0.5058 | 4.344 | 0.569 | 0.0019 | 0.0019 | 0.492 | 1.8 |
| C | 2.00 | 0.4333 | 4.192 | 0.542 | 0.0006 | 0.0006 | 0.421 | 0.6 |

The cuu window lasts only milliseconds of reaction time, so in practice the short-wave instability is
absolute.

### Every placement of the delay

![Fig. 5](figures/fig5_delays.png)

**Fig. 5.** Instability classes over the plane of the two delays $(\tau_h,\tau_v)$ at $h_e = 2$, for
$a = 1.6$ (unstable without delay) and $a = 2.3$ (stable without delay). Dashed: the long-wave boundary,
a straight line parallel to the diagonal. Purple: the short-wave onset curve. Dotted: models A, B and C.

Three features appear:

1. The long-wave boundary is the line $\tau_h-\tau_v = 1/(2\beta) - 1/a$, as predicted.
2. The stable region is a wedge between this line and the short-wave onset curve.
3. Local (platoon) stability is lost mainly through the delay of the own speed.

Cuu occupies only a thin band along the long-wave line. Everywhere else the instability is absolute.

### Nonlinear stop-and-go waves

On a ring of 20 cars with $a = 1$ and τ = 0.2, the placement of the delay also changes the fully developed
jams. At $h_e = 1.75$, model A gives larger and slower waves than the undelayed model (velocity amplitude
1.94 vs. 1.87, period 43.7 vs. 36.0). Model C gives smaller and faster waves (1.71, period 29.8), and
model B lies in between (1.89, 37.4).

![Fig. 6](figures/fig6_models.png)

**Fig. 6.** Stop-and-go waves for the three placements of the delay. (a) Velocity amplitude over the
headway (solid: stable, dotted: unstable). (b) Period. (c) Speed of one car over one period at
$h_e = 1.75$.

## Physical units

The Helbing–Tilch calibration of the OVM, $V(s)=V_1+V_2\tanh(C_1s-C_2)$, has the same slope profile as the
dimensionless model. Its length scale is $1/C_1 = 7.69$ m and its time scale $T_0 = 0.97$ s. Under this
map, $\beta$, $a$ and τ (and so string, short-wave and local stability) carry over exactly. The road
speed $c$ does not, so the physical classification is computed separately (Fig. 7).

**Table 3.** Dimensionless parameters in physical units (vehicle length 5 m).

| $h_e$ | $\beta$ | gap (m) | density (veh/km) | speed (km/h) | $a$ | κ (s⁻¹) | τ | τ $T_0$ (s) |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.42 | 4.4 | 107 | 2.6 | 0.5 | 0.51 | 0.1 | 0.10 |
| 1.5 | 0.79 | 8.2 | 76 | 11.1 | 0.83 | 0.85 | 0.3 | 0.29 |
| 2.0 | 1.00 | 12.1 | 59 | 24.3 | 1.6 | 1.65 | 0.5 | 0.49 |
| 2.5 | 0.79 | 15.9 | 48 | 37.5 | 2.3 | 2.37 | 0.75 | 0.73 |
| 3.0 | 0.42 | 19.8 | 40 | 46.0 | 2.5 | 2.57 | 1.0 | 0.97 |

![Fig. 7](figures/fig7_physical.png)

**Fig. 7.** Instability classes in physical units for the calibrated OVM (a–c), the IDM with car
parameters (d–f) and an IDM tuned for automated vehicles, $a_0 = 2$ m/s², $T = 1$ s (g–i). Columns:
model A, B and C. Dotted lines: measured driver reaction times, 0.7–1.5 s. Hatched: delays of automated
vehicles, 0.05–0.3 s.

The main findings in physical units:

- Calibrated OVM: it is already unstable without delay: long waves grow for gaps of 4.3–19.9 m, and the
  instability is absolute for gaps of about 9–18.5 m. A uniform reaction time makes platoons locally
  unstable from about 0.73 s, so the model predicts collisions for typical human reaction times.
- IDM with a uniform reaction time: without delay the IDM is cuu at 31–71 veh/km, matching the empirical
  picture. The cuu band stays in place up to about 0.7 s, and between 0.7 and 0.8 s the whole band turns
  absolutely unstable, at the lower end of measured reaction times.
- IDM with only the own speed delayed: the long-wave band closes at about 0.27 s, and the IDM is string
  stable at every density between 0.27 and about 0.68 s.
- Automated vehicles: a fast controller with human-like gains still amplifies noise. The tuned IDM stays
  string stable under a uniform delay up to 0.35 s. What counts for long waves is the mismatch between
  the delay of leader information and the delay of the vehicle's own speed. The tolerable mismatch is
  0.67 s at 40 veh/km, but only 47 ms at 60 veh/km and 4 ms at 80 veh/km.

**Table 4.** IDM with reaction time: predicted class, temporal growth rate σ, road-frame growth rate G(c),
and the growth rate measured in a simulation of the linearised IDM lattice (all in s⁻¹).

| Delays | ρ (veh/km) | τ (s) | Class | σ | G(c) | Simulation |
|---|---|---|---|---|---|---|
| uniform | 45 | 0.0 | cuu | 0.0010 | −0.0091 | −0.0082 |
| uniform | 60 | 0.6 | cuu | 0.0026 | −0.1121 | −0.1134 |
| uniform | 45 | 1.0 | au | 0.1096 | +0.0962 | +0.0944 |
| uniform | 20 | 1.4 | cdu | 0.0444 | −0.1630 | −0.1642 |
| τ_v = 0 (A) | 70 | 0.4 | cuu | 0.0116 | −0.0251 | −0.0264 |

## Validation

The linearised lattice is integrated with Heun's method (1500 vehicles, dt = 0.005, a velocity kick of
10⁻⁶ on vehicle 400). The growth rate is the log-slope along the ray $j = 400 + ct$ for
$t\in[120,250]$. All 16 cases agree in class with the theory. In 15 cases the deviation is at most 0.004.
The exception (A, 2.35, 0.89, 0.47) comes from two mirror modes that beat, which makes the local slope
oscillate around $G(c)$.

**Table 5.** Growth rate at a fixed road point, theory vs. simulation. Top: random parameter sets.
Bottom: the nine cases of Fig. 1.

| Model | $h_e$ | $a$ | τ | Class | G(c) theory | G(c) simulation |
|---|---|---|---|---|---|---|
| A | 3.38 | 0.50 | 0.57 | cdu | −0.7762 | −0.7762 |
| B | 1.78 | 1.09 | 0.50 | au | +0.2452 | +0.2415 |
| A | 2.35 | 0.89 | 0.47 | au | +0.0883 | +0.1037 |
| A | 2.81 | 1.34 | 0.17 | cdu | −0.0089 | −0.0119 |
| C | 2.00 | 2.30 | 0.50 | au | +0.4174 | +0.4145 |
| C | 2.00 | 1.60 | 0.10 | cuu | −0.1434 | −0.1458 |
| A | 1.65 | 1.96 | 0.31 | au | +0.0056 | +0.0025 |
| A | 1.45 | 1.85 | 0.30 | cuu | −0.0689 | −0.0710 |
| A | 2.00 | 1.60 | 0.30 | au | +0.1206 | +0.1175 |
| A | 2.42 | 0.30 | 0.30 | cdu | −0.1657 | −0.1689 |
| B | 2.16 | 1.76 | 0.30 | cuu | −0.0630 | −0.0657 |
| B | 1.88 | 1.08 | 0.30 | au | +0.1323 | +0.1286 |
| B | 2.26 | 0.24 | 0.30 | cdu | −0.1265 | −0.1302 |
| C | 1.89 | 1.07 | 0.30 | cuu | −0.0707 | −0.0724 |
| C | 1.88 | 0.51 | 0.30 | au | +0.1198 | +0.1160 |
| C | 2.30 | 0.18 | 0.30 | cdu | −0.1378 | −0.1405 |

<details>
<summary><b>Table 6.</b> Saddle continuation vs. min–max formula vs. simulation, just after the short-wave onset</summary>

$h_e = 2$, 2500 vehicles, fit over $t\in[200,400]$, time step ≈ 0.002 chosen to divide τ exactly.

| Model | $a$ | τ − τ* | ε | $w_g$ | Saddle | Min–max | Simulation |
|---|---|---|---|---|---|---|---|
| B | 2.3 | 0.002 | 0.0083 | 0.734 | −0.0572 | −0.0572 | −0.0582 |
| B | 2.3 | 0.006 | 0.0251 | 0.715 | −0.0328 | −0.0328 | −0.0339 |
| B | 2.3 | 0.012 | 0.0505 | 0.689 | +0.0027 | +0.0027 | +0.0007 |
| B | 2.3 | 0.020 | 0.0844 | 0.659 | +0.0477 | +0.0477 | +0.0463 |
| C | 1.5 | 0.002 | 0.0058 | 0.566 | +0.0003 | +0.0003 | −0.0010 |
| C | 1.5 | 0.006 | 0.0173 | 0.561 | +0.0124 | +0.0124 | +0.0111 |
| C | 1.5 | 0.012 | 0.0343 | 0.554 | +0.0301 | +0.0301 | +0.0287 |
| C | 1.5 | 0.020 | 0.0563 | 0.546 | +0.0531 | +0.0531 | +0.0516 |

The saddle value equals the min–max value to four digits. For G(c) = 0.0003 the sign is below the
resolution of a fit over t ≤ 400.
</details>

<details>
<summary><b>Table 7.</b> Convergence of G(c) and of the simulated growth rate</summary>

| | A (2, 1.6, 0.3) | B (2, 2.3, 0.4) | C (2, 2.3, 0.5) | B (1.78, 1.09, 0.5) |
|---|---|---|---|---|
| G(c), N = 8 | 0.1206372007 | 0.2898573906 | 0.4173794884 | 0.2451698849 |
| G(c), N = 30 | 0.1206372007 | 0.2898573906 | 0.4173794884 | 0.2451698849 |
| G(c), 12 ξ points | 0.1206372007 | 0.2898573906 | 0.4173794884 | 0.2451698849 |
| G(c), 192 ξ points | 0.1206372007 | 0.2898573906 | 0.4173794884 | 0.2451698849 |
| simulation, dt = 0.02 | 0.11770 | 0.28550 | 0.41286 | 0.23774 |
| simulation, dt = 0.01 | 0.11773 | 0.28522 | 0.41206 | 0.23764 |
| simulation, dt = 0.005 | 0.11774 | 0.28495 | 0.41202 | 0.23758 |
| simulation, dt = 0.0025 | 0.11774 | 0.28484 | 0.41199 | 0.23754 |

Simulations: 1200 vehicles, T = 150, fit over t ≥ 60. The remaining gap to G(c) is mainly the
finite-time $t^{-1/2}$ factor.
</details>

<details>
<summary>Supplementary figure: classes over reaction time and sensitivity</summary>

![Fig. S1](figures/figS_tau.png)

**Fig. S1.** Instability class over reaction time τ and sensitivity $a$ at $h_e = 2$ for models A, B and C,
with the analytic long-wave threshold.
</details>

## Repository and how to run

| File | What it does |
|---|---|
| `core.py` | OVM with delays τ_h, τ_v (models A, B, C): characteristic function, Newton refinement of roots, saddle-point solver. |
| `fast.py` | Classifier: Chebyshev collocation of the generator plus Newton refinement; computes S(η), G(c) and the class. |
| `onset.py` | Short-wave onset criterion f(ω) and the onset delay τ*. |
| `gen_model.py` | General model F(h, v, r) with three delays; IDM linearisation (car and automated-vehicle parameters). |
| `compute.py` | All numerics for the figures; each job writes `data/<job>.npz`. |
| `figures.py` | Draws Figs 1–7 and Fig. S1 from `data/` into `figures/`. |
| `paper_style.py` | Shared figure style (journal widths, fonts, class colours). |
| `verify.py` | Recomputes every table; writes `data/verify_<job>.json`. |
| `build_table_check.py` | Writes `table_check.csv`, each earlier table entry beside its recomputed value. |
| `data/` | Computed class maps, simulations, spectra and table checks. |
| `figures/` | The figures shown in this README. |

Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

```bash
pip install numpy scipy matplotlib

python figures.py                 # all figures as PNG (add --pdf for PDF)
python figures.py fig4            # one figure
python compute.py                 # recompute missing data (delete a data file to recompute it)
python compute.py plane_C         # one job
python verify.py onset validation idm pinch conv p1 counts beta   # recompute the tables
python build_table_check.py
```

The data are included, so `figures.py` runs at once. Recomputing everything takes about an hour on two
cores.

To classify one parameter set, save this as a script in the repository folder and run it:

```python
from core import Model
from fast import Fast

m = Model(a=1.6, he=2.0, tau=0.3, kind="B")   # kind "A", "B" or "C"
print(Fast(m).classify())                     # temporal growth, platoon root, G(c), eta*, class
```

Notes:

- Class codes in the data files: 0 string stable, 1 cuu, 2 au, 3 cdu, 4 locally unstable.
- In simulations the time step must divide every delay exactly. Otherwise different delays can round to
  the same number of steps.
- The stop-and-go branches of Fig. 6 (`data/fig6_branches.npz`) were taken from an earlier vector figure
  and checked against direct simulation. `compute.py` does not recompute them.

## References

**Convective and absolute instability**

1. R. J. Briggs, *Electron-Stream Interaction with Plasmas*, MIT Press, 1964. https://doi.org/10.7551/mitpress/2675.001.0001
2. P. Huerre, P. A. Monkewitz, Local and global instabilities in spatially developing flows, *Annu. Rev. Fluid Mech.* 22 (1990) 473–537. https://doi.org/10.1146/annurev.fl.22.010190.002353
3. B. Sandstede, A. Scheel, Absolute and convective instabilities of waves on unbounded and large bounded domains, *Physica D* 145 (2000) 233–277. https://doi.org/10.1016/S0167-2789(00)00114-7
4. B. Sandstede, A. Scheel, Relative Morse indices, Fredholm indices, and group velocities, *Discrete Contin. Dyn. Syst.* 20 (2008) 139–158. https://doi.org/10.3934/dcds.2008.20.139
5. W. van Saarloos, Front propagation into unstable states, *Phys. Rep.* 386 (2003) 29–222. https://doi.org/10.1016/j.physrep.2003.08.001

**Convective instability in traffic**

6. N. Mitarai, H. Nakanishi, Spatiotemporal structure of traffic flow in a system with an open boundary, *Phys. Rev. Lett.* 85 (2000) 1766–1769. https://doi.org/10.1103/PhysRevLett.85.1766
7. N. Mitarai, H. Nakanishi, Convective instability and structure formation in traffic flow, *J. Phys. Soc. Jpn.* 69 (2000) 3752–3761. https://doi.org/10.1143/JPSJ.69.3752
8. R. E. Wilson, Mechanisms for spatio-temporal pattern formation in highway traffic models, *Phil. Trans. R. Soc. A* 366 (2008) 2017–2032. https://doi.org/10.1098/rsta.2008.0018
9. J. A. Ward, R. E. Wilson, Criteria for convective versus absolute string instability in car-following models, *Proc. R. Soc. A* 467 (2011) 2185–2208. https://doi.org/10.1098/rspa.2010.0437
10. M. Treiber, A. Kesting, Evidence of convective instability in congested traffic flow: a systematic empirical and theoretical investigation, *Transp. Res. B* 45 (2011) 1362–1377. https://doi.org/10.1016/j.trb.2011.05.011
11. M. Treiber, A. Kesting, D. Helbing, Three-phase traffic theory and two-phase models with a fundamental diagram in the light of empirical stylized facts, *Transp. Res. B* 44 (2010) 983–1000. https://doi.org/10.1016/j.trb.2010.03.004
12. H. von Allwörden, *Stability of Micro- and Macroscopic Traffic Flow Models on the Transition from Circular Road to Infinite Lane*, PhD thesis, Universität Hamburg, 2020. https://ediss.sub.uni-hamburg.de/handle/ediss/8430
13. H. von Allwörden, I. Gasser, On a general class of solutions for an optimal velocity model on an infinite lane, *Transportmetrica A* 17 (2021) 258–277. https://doi.org/10.1080/23249935.2020.1778813

**Car-following models, string stability and reaction time**

14. M. Bando, K. Hasebe, A. Nakayama, A. Shibata, Y. Sugiyama, Dynamical model of traffic congestion and numerical simulation, *Phys. Rev. E* 51 (1995) 1035–1042. https://doi.org/10.1103/PhysRevE.51.1035
15. M. Bando, K. Hasebe, K. Nakanishi, A. Nakayama, Analysis of optimal velocity model with explicit delay, *Phys. Rev. E* 58 (1998) 5429–5435. https://doi.org/10.1103/PhysRevE.58.5429
16. E. N. Holland, A generalised stability criterion for motorway traffic, *Transp. Res. B* 32 (1998) 141–154. https://doi.org/10.1016/S0191-2615(97)00021-0
17. D. Helbing, B. Tilch, Generalized force model of traffic dynamics, *Phys. Rev. E* 58 (1998) 133–138. https://doi.org/10.1103/PhysRevE.58.133
18. M. Treiber, A. Hennecke, D. Helbing, Congested traffic states in empirical observations and microscopic simulations, *Phys. Rev. E* 62 (2000) 1805–1824. https://doi.org/10.1103/PhysRevE.62.1805
19. L. C. Davis, Modifications of the optimal velocity traffic model to include delay due to driver reaction time, *Physica A* 319 (2003) 557–567. https://doi.org/10.1016/S0378-4371(02)01457-7
20. G. Orosz, B. Krauskopf, R. E. Wilson, Bifurcations and multiple traffic jams in a car-following model with reaction-time delay, *Physica D* 211 (2005) 277–293. https://doi.org/10.1016/j.physd.2005.09.004
21. G. Orosz, G. Stépán, Subcritical Hopf bifurcations in a car-following model with reaction-time delay, *Proc. R. Soc. A* 462 (2006) 2643–2670. https://doi.org/10.1098/rspa.2006.1660
22. M. Treiber, A. Kesting, D. Helbing, Delays, inaccuracies and anticipation in microscopic traffic models, *Physica A* 360 (2006) 71–88. https://doi.org/10.1016/j.physa.2005.05.001
23. A. Kesting, M. Treiber, How reaction time, update time, and adaptation time influence the stability of traffic flow, *Comput.-Aided Civ. Infrastruct. Eng.* 23 (2008) 125–137. https://doi.org/10.1111/j.1467-8667.2007.00529.x
24. Y. Sugiyama et al., Traffic jams without bottlenecks: experimental evidence for the physical mechanism of the formation of a jam, *New J. Phys.* 10 (2008) 033001. https://doi.org/10.1088/1367-2630/10/3/033001
25. G. Orosz, R. E. Wilson, G. Stépán, Traffic jams: dynamics and control, *Phil. Trans. R. Soc. A* 368 (2010) 4455–4479. https://doi.org/10.1098/rsta.2010.0205
26. A. Kesting, M. Treiber, D. Helbing, Enhanced intelligent driver model to access the impact of driving strategies on traffic capacity, *Phil. Trans. R. Soc. A* 368 (2010) 4585–4605. https://doi.org/10.1098/rsta.2010.0084
27. R. E. Wilson, J. A. Ward, Car-following models: fifty years of linear stability analysis – a mathematical perspective, *Transp. Plan. Technol.* 34 (2011) 3–18. https://doi.org/10.1080/03081060.2011.530826
28. M. Treiber, A. Kesting, *Traffic Flow Dynamics*, Springer, 2013. https://doi.org/10.1007/978-3-642-32460-4
29. D. Ngoduy, Linear stability of a generalized multi-anticipative car following model with time delays, *Commun. Nonlinear Sci. Numer. Simul.* 22 (2015) 420–426. https://doi.org/10.1016/j.cnsns.2014.08.019
30. J. Sun, Z. Zheng, J. Sun, Stability analysis methods and their applicability to car-following models in conventional and connected environments, *Transp. Res. B* 109 (2018) 212–237. https://doi.org/10.1016/j.trb.2018.01.013
31. M. Green, "How long does it take to stop?" Methodological analysis of driver perception-brake times, *Transp. Hum. Factors* 2 (2000) 195–216. https://doi.org/10.1207/STHF0203_1

**Automated and connected vehicles**

32. J. Ploeg, N. van de Wouw, H. Nijmeijer, Lp string stability of cascaded systems: application to vehicle platooning, *IEEE Trans. Control Syst. Technol.* 22 (2014) 786–793. https://doi.org/10.1109/TCST.2013.2258346
33. J. I. Ge, G. Orosz, Dynamics of connected vehicle systems with delayed acceleration feedback, *Transp. Res. C* 46 (2014) 46–64. https://doi.org/10.1016/j.trc.2014.04.014
34. A. Tordeux, J.-P. Lebacque, S. Lassarre, Robustness analysis of car-following models for full speed range ACC systems, arXiv:1911.11805 (2019). https://arxiv.org/abs/1911.11805
35. M. Montanino, V. Punzo, On string stability of a mixed and heterogeneous traffic flow: a unifying modelling framework, *Transp. Res. B* 144 (2021) 133–154. https://doi.org/10.1016/j.trb.2020.11.009
36. G. Gunter et al., Are commercially implemented adaptive cruise control systems string stable?, *IEEE Trans. Intell. Transp. Syst.* 22 (2021) 6992–7003. https://doi.org/10.1109/TITS.2020.3000682
37. A. Samii, R. de Haan, N. Bekiaris-Liberis, Experimental implementation and validation of predictor-based CACC for vehicular platoons with distinct actuation delays, arXiv:2507.21579 (2025). https://arxiv.org/abs/2507.21579

**Delay equations and numerical methods**

38. J. K. Hale, S. M. Verduyn Lunel, *Introduction to Functional Differential Equations*, Springer, 1993. https://doi.org/10.1007/978-1-4612-4342-7
39. K.-J. Engel, R. Nagel, *One-Parameter Semigroups for Linear Evolution Equations*, Springer, 2000. https://doi.org/10.1007/b97696
40. R. Wong, *Asymptotic Approximations of Integrals*, SIAM, 2001. https://doi.org/10.1137/1.9780898719260
41. D. Breda, S. Maset, R. Vermiglio, Pseudospectral differencing methods for characteristic roots of delay differential equations, *SIAM J. Sci. Comput.* 27 (2005) 482–495. https://doi.org/10.1137/030601600
42. W. Michiels, S.-I. Niculescu, *Stability and Stabilization of Time-Delay Systems*, SIAM, 2007. https://doi.org/10.1137/1.9780898718645
