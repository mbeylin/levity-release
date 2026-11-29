# Cosmic Levity: Late-Time Acceleration From Baryonic Structure Formation

**Mark Beylin**  
November 28, 2026

---

## Abstract

We propose that late-time cosmic acceleration is neither a static vacuum constant nor a new dark-energy fluid, but the causal, horizon-scale geometric counterpart to the emergence of macroscopic cosmic structure (**Cosmic Levity**). Setting the cosmological constant strictly to zero while preserving constant local atomic clocks, covariant matter conservation, and an unmodified scalar Planck mass, we construct a concrete five-parameter realization—**one fewer parameter than flat $\Lambda$CDM**, with no fitted dark-energy amplitude or infrared mass scale. As ordinary baryonic gas collapses into the cosmic web, active two-phase reorganization dynamically charges a causally transported geometric relaxation governed by the measured intergalactic thermal history and scaled by hydrogen's atomic velocity dispersion ($36.10\,\mathrm{km\,s^{-1}}$), self-regulated by a compensating geometric memory vector that drives the background smoothly toward a General-Relativistic de Sitter state. Evaluated natively in `CLASS` across six cosmological likelihood blocks ($N = 11{,}875$), the model predicts $H_0 = 67.61\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ (spanning $67.3\text{--}67.9$ across filtering-mass and thermal-history brackets) and a late-time expansion turnover ($w_{\rm eff}(0) = -0.853$), outperforming six-parameter flat $\Lambda$CDM by **$\Delta Q_6 = -12.66$** (**marginalized $-12.89$**; **raw $\Delta\mathrm{BIC}_6 = -22.05$**, or **$-12.3$ to $-14.5$** under explicit trial-factor and Gaussian filtering-mass charges, and **$-11.0$ to $-13.2$** under a wider log-uniform filtering-mass prior). The joint preference persists at the locked parameters across Pantheon+ ($-10.02$), Union3 ($-13.14$), and supernova-free data ($-7.99$), scalar-sector General Relativity is recovered to $\sim 10^{-5}$ at $k = 0.1\,\mathrm{Mpc}^{-1}$ (and $\sim 10^{-3}$ at $k = 0.01\,\mathrm{Mpc}^{-1}$), and standard sirens receive a decisive, parameter-free prediction: gravitational waves travel at $c$ with a $12.2\%$ distance deficit at $z = 1$ (**$\Xi(1) = 0.878$**).

---

## 1. Introduction

Since Type Ia supernovae established that the expansion of the universe is accelerating (Riess et al. 1998; Perlmutter et al. 1999), standard cosmology has described that acceleration with a static cosmological constant $\Lambda$. Six-parameter flat $\Lambda$CDM fits the cosmic microwave background (CMB), baryon acoustic oscillations (BAO), weak lensing, and supernovae with remarkable economy. Yet its success leaves three deep physical puzzles unresolved.

First, $\Lambda \approx 2.1\,H_0^2 \sim 10^{-122}\,M_{\rm Pl}^2$ is an unexplained infrared constant: if Standard Model vacuum energy is canceled or sequestered at high energies ($\Lambda_{\rm eff} = 0$; Kaloper & Padilla 2014), cosmic acceleration must emerge dynamically from gravitation and matter. Second, acceleration played no role during Big Bang Nucleosynthesis, recombination, or the Dark Ages; it turned on only in the late universe ($z \lesssim 0.7$), immediately after primordial gas fragmented into the cosmic web and star formation climbed toward Cosmic Noon ($z \approx 1.5\text{--}2$; Madau & Dickinson 2014). Third, recent combinations of DESI DR2 BAO (DESI Collaboration 2025), recalibrated DES-Dovekie supernovae (Popovic et al. 2026, whose updated calibration lowered the combined DES + DESI + Planck deviation from $4.2\sigma$ to $3.2\sigma$), and Planck CMB data continue to favor an effective acceleration density that rose to a shallow peak around $z \approx 0.4\text{--}0.5$ and is now declining ($w_0 > -1$, $w_a < 0$; Cortês & Liddle 2024)—behavior a static constant ($w \equiv -1$) cannot reproduce.

Conventional extensions each carry steep costs. Scalar dark-energy fields and fluid parameterizations (Chevallier & Polarski 2001; Linder 2003) introduce new free parameters and light degrees of freedom, while often encountering ghost or gradient instabilities across the phantom divide $w = -1$. Local modified-gravity theories ($f(R)$, Horndeski models, or curvature-coupled nonlocal actions) alter local gravity or induce a cosmological drift in the scalar Planck mass, clashing with Solar-System, Lunar Laser Ranging, gravitational-wave speed, or peculiar-velocity bounds unless intricate nonlinear screening mechanisms are added.

This paper develops and tests an alternative physical framework—**Cosmic Levity**—resting on a simple macroscopic hypothesis: whereas local mass-energy focuses spacetime inward and decelerates expansion (gravity), the irreversible emergence of macroscopic physical order drives a bounded, causal, horizon-scale geometric relaxation (levity). To test this principle quantitatively, we construct a concrete five-parameter realization—requiring only the standard early-universe and matter parameters $(\omega_b, \omega_c, \ln(10^{10} A_s), n_s, \tau_{\rm reio})$ together with atomic hydrogen physics, the measured intergalactic thermal history, and linear baryon acoustic filtering—with zero cosmological constant and zero fitted dark-energy parameters.

We build the argument step by step. Section 2 states the general principle of Cosmic Levity and motivates its concrete baryonic realization. Section 3 summarizes the observational barriers that rule out simpler local matter-coupled modifications of gravity. Section 4 constructs the complete covariant field equations, analyzes the causal principal symbol of the auxiliary sector, and derives the linear perturbation system (with full equations, initial data, and closures collected in Appendix A). Section 5 derives the resulting gravitational-wave propagation signature and compares it with LVK GWTC-4.0 v2 standard sirens. Section 6 tests the locked five-parameter model natively in `CLASS` across six likelihood blocks ($N = 11{,}875$), locked supernova-catalog swaps, supernova-free data, and external growth probes. Section 7 then examines filtering-mass and filtering-kernel robustness, pre-reionization IGM thermal histories, regulator sensitivity, transparent model-selection accounting, far-future background evolution, and decisive falsification tests; Section 8 states the theory's domain of validity and open problems; and Section 9 summarizes our conclusions.

---

## 2. The Principle of Cosmic Levity

### 2.1 Gravity and Levity as Complementary Macroscopic Responses

In General Relativity with $\Lambda_{\rm eff} = 0$, Einstein's tensor $G_{\mu\nu}$ responds to local stress-energy $T_{\mu\nu}^{\rm mat}$. On homogeneous cosmological scales, positive-pressure mass-energy curves spacetime inward and decelerates expansion ($\rho_{\rm tot} + 3p_{\rm tot} > 0 \implies \ddot{a} < 0$). That inward focusing is **gravity**.

While General Relativity already responds to inhomogeneous stress, momentum, and spacetime curvature, its local field equations contain no coarse-grained constitutive response to the macroscopic **configurational ordering state** of matter—distinguishing a smooth, high-symmetry primordial plasma from a universe whose baryons have collapsed irreversibly into gravitationally bound, differentiated structure. **Cosmic Levity** elevates that hypothesized constitutive response into a general macroscopic principle:

> **The Principle of Cosmic Levity.** *Local mass-energy curves spacetime inward and decelerates cosmic expansion (gravity). Opposite to this local focusing, the irreversible emergence of macroscopic physical order drives a bounded, causal, horizon-scale geometric relaxation of spacetime (levity). This relaxation operates within a single spacetime metric with exact covariant matter conservation ($\nabla^\mu T_{\mu\nu}^{\rm mat} = 0$), strictly constant local atomic clocks and particle masses, constant scalar-sector Planck mass ($M_{\rm eff}^2 = 1$), causal propagation at or below $c$, and unmodified scalar-sector General Relativity on local and subhorizon scales.*

Stated in this timeless form, the principle is a macroscopic hypothesis about how spacetime responds to structure formation, independent of any single astrophysical implementation. While conceptually akin to emergent-gravity ideas linking cosmic expansion to macroscopic degrees of freedom (e.g., Padmanabhan 2012), Cosmic Levity operates covariantly through the irreversible emergence of matter organization rather than horizon surface counting. It does not invoke a new substance, a fifth force, or varying fundamental constants: whenever we refer below to an effective density $\bar{\rho}_{\rm eff}$ or equation of state $w_{\rm eff} \equiv \bar{p}_{\rm eff}/\bar{\rho}_{\rm eff}$, we are simply moving the geometric relaxation tensor to the right-hand side of the Friedmann equations for direct comparison with standard cosmological diagnostics.

### 2.2 A Concrete Baryonic Realization

To confront this general principle with precision cosmological data without inventing arbitrary dark-energy thresholds or lag scales, we construct a specific realization in which the dominant late-time ordering transition is traced by **ordinary baryonic gas collapsing into the cosmic web**.

Unlike collisionless cold dark matter—whose small-scale cutoff depends on unknown dark-sector particle physics—ordinary baryons interact electromagnetically, experience thermal gas pressure, and cool through atomic transitions. Between early cosmic structure formation and the present epoch, cosmic gas moves cleanly through three macroscopic phases:

1. **The early diffuse / reionization-heated phase ($z \gtrsim 6$).** Prior to reionization, neutral gas cooled adiabatically; following reionization ($z \sim 6\text{--}8$), photoheating raises the intergalactic medium (IGM) to $T_0 \sim 6000\text{--}14000\,\mathrm{K}$, driving acoustic waves that smooth baryonic density fluctuations below Gnedin's (2000) time-integrated **baryon filtering mass** $M_F(z)$ (physical radius $R_{F,\rm phys}$). In our baseline specification, we extrapolate the post-reionization $6000\,\mathrm{K}$ floor above $z = 5.4$ to isolate the photoionized filtering scale ($P \approx 0$ at high $z$), and test physical cold pre-reionization IGM histories explicitly in Section 7.2.
2. **Active cosmic-web assembly ($z \sim 5 \to 0.5$).** As gravitational instability amplifies primordial perturbations, linear fluctuations cross the filtering threshold ($\sigma(M_F, z) = 1$ near $z \approx 5.2$) and reach half-filling ($p_F = 1/2$) near Cosmic Noon ($z \approx 1.77$). Thermal pressure can no longer support gas above $M_F(z)$, and baryons collapse anisotropically into sheets, filaments, and star-forming halos. Causal horizon-scale relaxation delays the macroscopic order parameter $P(z)$ behind $p_F(z)$ by the Cattaneo response lag $\Delta N = (12 + \varepsilon_H)/36 \approx 7/24 = 0.292$ e-folds in matter domination (Eq. 10; $\ln[(1+1.77)/(1+1.05)] = 0.301$), placing the peak of active two-phase reorganization at $z_{\rm pk} = 1.05$.
3. **Post-transition maturity ($z \lesssim 0.5 \to 0$).** By today, most accessible gas on filtering scales has already entered the cosmic web ($p_F(0) = 0.752$, $P(0) = 0.706$), the rate of new two-phase reorganization declines, and cosmic star formation has fallen by an order of magnitude since Cosmic Noon.

Four clean physical features then dictate the mathematical form of our realization (denoting the matter four-velocity by $u_m^\mu$ and its expansion scalar by $\Theta \equiv \nabla_\mu u_m^\mu$, equal to $3H$ on FLRW):

- **Transition susceptibility rather than cumulative stock:** Acceleration is sourced not by the cumulative collapsed fraction $P$ (which grows monotonically), but by the symmetric **two-phase transition susceptibility** $\chi(P) = 4P(1 - P)$—equivalently four times the binary occupancy variance, or twice the binary linear entropy $1 - \mathrm{Tr}\,\rho^2 = 2P(1-P)$—which vanishes in both the smooth primordial plasma ($P = 0$) and the fully mature limit ($P = 1$), peaking at half-filling ($P = 1/2$). This naturally produces a late-time expansion turnover ($w_{\rm eff}$ crossing $-1$ at $z = 0.432$ and easing to $w_{\rm eff}(0) = -0.853$).
- **Atomic scale instead of a tuned infrared constant:** Rather than introducing a fitted dark-energy amplitude $M_{\rm RT} \sim 10^{-33}\,\mathrm{eV}$, the gravitational charge density $q \equiv \frac{8\pi G}{3}\rho_q$ is accumulated dynamically from baryonic collapse scaled by the dimensionless ratio $W_F \equiv \Theta R_{F,\rm phys}/v_{\rm atom}$, where $\Theta R_{F,\rm phys} = 3H R_{F,\rm phys}$ is the expansion scalar times the physical filtering radius (carrying an explicit factor of $3$ relative to the radial Hubble speed $H R_{F,\rm phys}$) and $v_{\rm atom} \equiv c\sqrt{\mathrm{Ry}/m_p c^2} = 36.10\,\mathrm{km\,s^{-1}}$ is hydrogen's fundamental one-dimensional proton thermal/virial velocity dispersion at $k_B T = \mathrm{Ry}$. Together with the measured IGM thermal history $T_0(z)$, this replaces a 122-order-of-magnitude vacuum hierarchy with known atomic physics, predicting $H_0$ directly from the five standard matter and primordial parameters.
- **Compensating geometric memory and self-regulation:** Because a changing charge density $q(x)$ would violate $\nabla^\mu T_{\mu\nu}^{\rm mat} = 0$ on its own, Einstein's equations require a compensating timelike geometric vector $A_\mu$ ("cosmic flywheel"). Rising $q$ drives $A_0 < 0$, which simultaneously preserves matter conservation, self-regulates further charge growth so the background relaxes smoothly toward a General-Relativistic de Sitter state in the far future, and leaves a distinctive $12.2\%$ reduction in gravitational-wave luminosity distances at $z = 1$.
- **Causal protection of subhorizon scalar gravity:** Both the order parameter $P(x)$ and the spatial charge flux $J_Q^\mu$ obey relativistic causal wave equations with horizon-scale damping. Under retarded zero-mode initial data (zero homogeneous incoming waves), the slowly varying forced response on subhorizon scales ($k \gg 6\mathcal{H}$, where $\mathcal{H} = aH$) is suppressed as $(6\mathcal{H}/k)^2$, recovering scalar-sector General Relativity on galaxy-clustering and lensing scales without nonlinear screening potentials.

---

## 3. Empirical Barriers Shaping Matter-Coupled Gravity

Before writing the field equations, it is useful to recall four stringent observational barriers that exclude simpler ways of coupling gravity to matter organization:

1. **Local equivalence principle and Solar-System bounds:** Allowing Newton's constant $G$ to vary locally with matter density conflicts with weak equivalence (MICROSCOPE: $|\eta_{\rm EP}| \lesssim 10^{-15}$; Touboul et al. 2022), strong equivalence in triple-pulsar timing (PSR J0337+1715; Voisin et al. 2020), Cassini Shapiro delay ($|\gamma_{\rm PPN} - 1| \le 2.3\times 10^{-5}$; Bertotti et al. 2003), Lunar Laser Ranging ($|\dot{G}/G| < 2.2\times 10^{-3} H_0$; Hofmann & Müller 2018), and GW170817 ($|c_T/c - 1| < 10^{-15}$; Abbott et al. 2017). Merely weakening $G_{\rm eff} \to 0$ also yields at most coasting ($\ddot{a} = 0$), never acceleration.
2. **Running scalar Planck mass in curvature-coupled nonlocal actions:** Nonlocal actions of the form $R[1 + f(\Box^{-1} R)]$ (Deser & Woodard 2019; Maggiore & Mancarella 2014; Foffa, Maggiore & Mitsou 2014) induce an $O(1)$ cosmological drift in the **scalar** effective Newton constant, violating Lunar Laser Ranging bounds by factors of $56\text{--}330$ (Belgacem et al. 2019c). By contrast, a covariantly conserved transverse geometric relaxation tensor built from an auxiliary vector preserves a strictly constant scalar Planck mass ($M_{\rm eff}^2 \equiv 1$, $G_{\rm eff} = G + O(H_0^2/k^2)$ on short scales; Kehagias & Maggiore 2014; Dirian et al. 2016; Maggiore 2017; Belgacem et al. 2018a)—motivating an extrapolated static Solar-System deviation of order $|\gamma_{\rm PPN} - 1| \sim (H_0 r)^2 \sim 5\times 10^{-24}$ at $1\,\mathrm{AU}$ from static `RT` solutions (a dedicated matched nonlinear weak-field calculation for the quadratic regulated model remains for future work)—while leaving pure **tensor** propagation friction unconstrained by Lunar Laser Ranging.
3. **Unconstrained *in-out* Lagrange multipliers:** Imposing a matter-sourced constraint inside a standard single-copy *in-out* action produces an adjoint scalar $\Box\lambda = -R f'(U)$ that shifts baryon masses by $O(10^2)$ at $z = 0$. Causal (*in-in* / Schwinger–Keldysh) equations of motion eliminate this unphysical adjoint feedback identically.
4. **Instantaneous local algebraic coupling:** Allowing the susceptibility $\chi$ to track local matter overdensity $\delta_m(\mathbf{x}, t)$ instantaneously enhances the Newtonian potential to $\mu(0) = 1.533$, boosting low-redshift peculiar velocities by $+11.4\%$ ($\Delta\chi^2 = +14.9$ to $+17.1$ against local velocity surveys). Relativistic causal transport removes this anomaly by four orders of magnitude.

These four barriers point directly to the architecture constructed below: a single metric with $\nabla^\mu T_{\mu\nu}^{\rm mat} = 0$, constant scalar Planck mass, a covariantly conserved geometric relaxation tensor driven by a timelike auxiliary vector $A_\mu$, and causal hyperbolic transport of both the order parameter $P(x)$ and gravitational charge flux $J_Q^\mu$.

---

## 4. Covariant Field Equations and Linear Perturbation Theory

### 4.1 Metric and Geometric-Vector Field Equations

Working in units $c = 1$ with $\Lambda_{\rm eff} = 0$ and denoting the gravitational charge density by $q \equiv \frac{8\pi G}{3}\rho_q$, we generalize Maggiore's covariantly conserved transverse-projected (`RT`) trace stress (Maggiore 2014; Maggiore & Mancarella 2014; Belgacem et al. 2018a) into a nonlinear geometric relaxation tensor built from $(g_{\mu\nu}, q, A_\mu)$:
$$\boxed{G_{\mu\nu} + 3q\,g_{\mu\nu} - (\nabla_\mu A_\nu + \nabla_\nu A_\mu) + 2\bigl(A_\mu A_\nu - g_{\mu\nu} A_\alpha A^\alpha\bigr) + c_E\bigl(\hat{u}_\mu E_\nu + \hat{u}_\nu E_\mu\bigr) = 8\pi G\,T_{\mu\nu}^{\rm mat},}$$
where $\hat{u}_\mu \equiv A_\mu / \sqrt{-A_\alpha A^\alpha}$ is the unit timelike direction of $A_\mu$ and $E_\nu \equiv \hat{u}^\alpha F_{\alpha\nu}$ is the electric part of $F_{\mu\nu} \equiv \nabla_\mu A_\nu - \nabla_\nu A_\mu$. The auxiliary vector $A_\mu$ is fixed dynamically by the contracted Bianchi identity ($\nabla^\mu T_{\mu\nu}^{\rm mat} = 0$):
$$\nabla^\mu\!\Bigl[3q\,g_{\mu\nu} - (\nabla_\mu A_\nu + \nabla_\nu A_\mu) + 2\bigl(A_\mu A_\nu - g_{\mu\nu} A^2\bigr) + c_E\bigl(\hat{u}_\mu E_\nu + \hat{u}_\nu E_\mu\bigr)\Bigr] = 0.$$

The quadratic term $2(A_\mu A_\nu - g_{\mu\nu} A^2)$ and Weyl-electric regulator $c_E(\hat{u}_\mu E_\nu + \hat{u}_\nu E_\mu)$ have sharp geometric meanings. First, under a local Weyl rescaling $g_{\mu\nu} \to e^{2\sigma} g_{\mu\nu}$ and $A_\mu \to A_\mu - \partial_\mu\sigma$, the trace-free part of $G_{\mu\nu} - (\nabla_\mu A_\nu + \nabla_\nu A_\mu) + 2 A_\mu A_\nu$ is **exact Weyl-covariant uniquely at the coefficient $2$**, matching the symmetric Ricci tensor of a pure Weyl non-metricity connection ($\tilde{\nabla}_\lambda g_{\mu\nu} = -2 A_\lambda g_{\mu\nu}$). Simultaneously, unlike higher-power quartic couplings or general quadratic trace coefficients, this quadratic coupling cancels the high-$k$ scalar subprincipal instability coefficient $C_{\rm split} \equiv 0$ (even with metric backreaction) and restores standard $2\mathcal{H}$ Hubble friction to helicity-1 vector modes at $c_E = 0$ (with the regulator active, helicity-1 vector friction becomes $2\mathcal{H}[1 + c_E(1+\delta_M)/(1+c_E)]$, or $2\mathcal{H}[1 + (1+\delta_M)/5]$ at $c_E = 1/4$). Second, because $A_\mu = (A_0(t), \mathbf{0})$ has $F_{\mu\nu} \equiv 0$ on FLRW, the $c_E$ term vanishes identically on the homogeneous background and in the tensor sector ($c_T \equiv c$), entering only in scalar and vector perturbations where it splits the vector principal symbol cleanly. Note that replacing $\hat{u}_\mu$ with the already-defined matter four-velocity $u_{m,\mu}$ in the regulator, $T_{\mu\nu}^E = c_E(u_{m,\mu} u_m^\alpha F_{\alpha\nu} + u_{m,\nu} u_m^\alpha F_{\alpha\mu})$, leaves both the FLRW background and all first-order linear cosmological perturbations identically unchanged (since $\bar{u}_{m,\mu} = \bar{\hat{u}}_\mu$ and $\bar{F}_{\mu\nu} = 0$ on FLRW) while eliminating the division by $\sqrt{-A^2}$ at $A_\mu \to 0$ wherever $u_m^\mu$ is defined (Section 8).

### 4.2 Dynamical Baryonic Charging and Causal Flux

The gravitational charge density $q$ is sourced by baryonic cosmic-web reorganization and transported spatially by a causal Maxwell–Cattaneo flux $J_Q^\mu$ ($u_{m,\mu} J_Q^\mu = 0$, $h_{\mu\nu} \equiv g_{\mu\nu} + u_{m,\mu} u_{m,\nu}$):
$$\boxed{u_m^\mu\bigl(\nabla_\mu - 3 A_\mu\bigr)q + \nabla_\mu J_Q^\mu = \kappa\left(\frac{8\pi G\,\rho_b}{3}\right)\!\left(\frac{\Theta\,R_{F,\rm phys}}{v_{\rm atom}}\right)\chi(P)\,\max\!\bigl(0, u_m^\mu\nabla_\mu P\bigr), \qquad \kappa \equiv 1,}$$
$$\tau_{\rm rel}\,h^\mu{}_\nu u_m^\alpha\nabla_\alpha J_Q^\nu + J_Q^\mu = -D_H\,h^{\mu\nu}\nabla_\nu q, \qquad \tau_{\rm rel} = \frac{1}{2\Theta}, \qquad D_H = \alpha_D c^2\tau_{\rm rel} = \frac{\alpha_D c^2}{2\Theta},$$
where $\chi(P) = 4P(1 - P)$, $R_{F,\rm phys}(a) = a\,[3 M_F(a)/(4\pi\bar{\rho}_{m,0})]^{1/3}$, and $v_{\rm atom} \equiv c\sqrt{\mathrm{Ry}/m_p c^2} = 36.10\,\mathrm{km\,s^{-1}}$ (CODATA $v_{\rm atom}/c = 1.20419\times 10^{-4}$). The transport operator $u_m^\mu(\nabla_\mu - 3 A_\mu)q$ is the Weyl-covariant derivative for a weight $-3$ density; as shown in Section 7.4, weight $w > 2$ is required for a linearly stable future General-Relativistic de Sitter fixed point.

In the frozen-background longitudinal principal symbol of the coupled $(A_\mu, q, J_Q^\mu)$ auxiliary sector (about constant timelike $A_\mu$),
$$\det L(\omega, k) = -2(\omega^2 - k^2)(\omega^2 - \alpha_D k^2)\Bigl[(1 + c_E)\omega^2 - (1 - c_E)k^2\Bigr].$$
Choosing $\alpha_D = 1$ with $c_E > 0$ collides the charge-flux speed $c_Q = \sqrt{\alpha_D}\,c$ with the luminal mode $\omega^2 = k^2$, opening a coupled Jordan block. Fixing the explicit pre-specified convention **$c_E \equiv 1/4$ and $\alpha_D \equiv 1/2$** inside the open causal domain $(0, 1)^2$ separates all four characteristic speeds strictly on $(0, c]$ with complete eigenspaces:
$$\begin{aligned}
c_+^2 / c^2 &= 1\ (c_+ = c), & c_V^2 / c^2 &= \frac{1}{1 + c_E} = \frac{4}{5}\ (c_V = 0.894\,c), \\
c_-^2 / c^2 &= \frac{1 - c_E}{1 + c_E} = \frac{3}{5}\ (c_- = 0.775\,c), & c_Q^2 / c^2 &= \alpha_D = \frac{1}{2}\ (c_Q = 0.707\,c).
\end{aligned}$$
The frozen $(A_\mu, q, J_Q^\mu)$ auxiliary sector therefore has four distinct real causal propagation speeds and no coupled Jordan blocks on expanding backgrounds ($\Theta > 0$, timelike $A_\mu \neq 0$); constructing a common positive symmetrizer for the full nonlinear metric-plus-matter-plus-auxiliary system remains an open mathematical task (Section 8).

### 4.3 Linear Baryon Filtering Mass and Relativistic Cattaneo Order Field

Thermal gas pressure smooths linear baryonic perturbations below Gnedin's (2000) time-integrated filtering scale (see also Naoz & Barkana 2007). Adopting Gnedin's matter-era kernel ($a \propto t^{2/3}$, $D_+ \propto a$) and the half-wavelength comoving radius $R_F = \pi/k_F$ (one-eighth of Gnedin's $2\pi/k_F$ mass definition, an $O(1)$ convention accounted for when comparing against hydrodynamic halo masses):
$$\begin{aligned}
\frac{1}{k_F^2(a)} &= \frac{3}{a}\int_0^a \frac{da'}{k_{J,\mathrm{com}}^2(a')}\!\left(1 - \sqrt{\frac{a'}{a}}\right), \\
k_{J,\mathrm{com}}(a) &= \frac{a}{c_s(a)}\sqrt{4\pi G\bar{\rho}_m(a)}, \quad M_F(a) = \frac{4\pi}{3}\bar{\rho}_{m,0}\!\left(\frac{\pi}{k_F(a)}\right)^3,
\end{aligned}$$
where $c_s = \sqrt{\frac{5}{3}k_B T_0/(\mu m_p)}$ ($\mu = 0.59$ post-reionization). Our baseline photoionized IGM temperature $T_0(z)$ interpolates the four Ly$\alpha$-forest anchors of Walther (2018) and Walther et al. (2019)—$(0.03, 6000\,\mathrm{K})$, $(1.8, 7000\,\mathrm{K})$, $(3.4, 14000\,\mathrm{K})$, and $(5.4, 6000\,\mathrm{K})$—via shape-preserving PCHIP (held flat at $6000\,\mathrm{K}$ above $z = 5.4$). Because nonlinear halo baryon retention and instantaneous gas accretion thresholds in radiation-hydrodynamic simulations can differ from the linear filtering mass by a factor of $\sim 2$ (Okamoto, Gao & Theuns 2008; Noh & McQuinn 2014), we test both explicit $0.5\times\text{--}2\times M_F$ mass rescalings and the exact general growth-dependent Gnedin filtering equation directly in Section 7.1. At every trial cosmology, we compute the linear matter power spectrum live inside `CLASS`, evaluate the top-hat variance $\sigma(M_F(z), z)$, and obtain the closed-form Doroshkevich (1970) / Lee & Shandarin (1998) one-axis cosmic-web collapse fraction $p_F(z) = \Pr(\lambda_1 > 1/\sigma(M_F(z), z))$.

The macroscopic order parameter $P(x)$ evolves via a relativistic Cattaneo equation (Cattaneo 1948; Israel & Stewart 1979) propagating at $c$ with Hubble-volume relaxation rate $\Theta = \nabla_\mu u_m^\mu$ (critically damped for the homogeneous mode at constant $H$, with repeated pole at $-2\Theta = -6H$):
$$\boxed{\bigl(-\Box_{\rm ret} + 3\Theta\,u_m^\mu\nabla_\mu + 4\Theta^2\bigr)\,P(x) = 4\Theta^2\,p_F(x).}$$

### 4.4 FLRW Background and Synchronous-Gauge Linear Perturbations

On spatially flat FLRW ($ds^2 = a^2[-d\tau^2 + d\mathbf{x}^2]$, $\mathcal{H} = a'/a = aH$, $N = \ln a$, $\varepsilon_H = d\ln H/dN$), writing $A_0^{\rm conf} = \frac{M_2}{3}\bar{W} = \mathcal{H}\delta_M \equiv -\mathcal{H}\phi$ (where $M_2$ is an arbitrary internal reference scale that cancels identically in all observables, and $m_m \equiv M_2/9$) yields the closed background system:
$$\frac{8\pi G}{3}\bar{\rho}_{\rm eff} = \bar{q} + \frac{2 m_m}{a^2}(\bar{W}' - \mathcal{H}\bar{W}), \qquad \frac{8\pi G}{3}\bar{p}_{\rm eff} = -\bar{q} - \frac{2 m_m}{a^2}\mathcal{H}(1 - \phi)\bar{W},$$
$$\bar{W}'' = \bigl[\mathcal{H}' + (4 - 3\phi)\mathcal{H}^2\bigr]\bar{W} - \frac{a^2}{2 m_m}\bar{q}', \qquad P_{NN} + (12 + \varepsilon_H)P_N + 36(P - p_F) = 0,$$
$$\frac{d\bar{q}}{dN} - 3\delta_M\bar{q} = \left(\frac{8\pi G\bar{\rho}_b}{3}\right)W_F\,\chi(P)\,\max(0, P_N), \qquad W_F = \frac{3 a H R_{F,\rm comov}}{v_{\rm atom}}.$$
Because $\delta_M < 0$ during cosmic-web charging, $-3\delta_M\bar{q} = +3|\delta_M|\bar{q}$ acts as a self-regulating relaxation rate that vanishes automatically as $\delta_M \to 0$. Background and perturbation initial data are fixed by retarded zero-mode initial conditions at $a_{\rm ini} = 10^{-4}$ ($N_{\rm ini} = -9.2104$; full specification and start-epoch convergence check in Appendix A). At locked precision, the `CLASS`-normalized numerical Bianchi residual $\frac{8\pi G}{3}|d\bar{\rho}_{\rm eff}/dN + 3(\bar{\rho}_{\rm eff} + \bar{p}_{\rm eff})|/H^2$ holds to $2.95\times 10^{-11}$, with Cattaneo overshoot $\max(P - p_F) = 1.37\times 10^{-20}$.

Linearizing the eight-variable perturbation system $(\delta P, \delta P', \delta W, \delta W', s, s', \delta q, \psi_q \equiv a\nabla_\mu J_Q^\mu)$ in synchronous gauge (Ma & Bertschinger 1995) inside our modified `CLASS` solver yields the active-branch ($\bar{P}' > 0$) charge, flux, and regulator equations (complete base equations, inactive branch, and perturbation closures in Appendix A):
$$\delta q' = -3\mathcal{H}\phi\,\delta q + M_2\,\bar{q}\,\delta W - \psi_q + \bar{r}_b\,W_F\!\left[\chi(\bar{P})\bar{P}'\left(\delta_b + \frac{\delta W_F}{W_F}\right) + \chi'(\bar{P})\bar{P}'\delta P + \chi(\bar{P})\delta P'\right],$$
$$\psi_q' = -6\mathcal{H}\psi_q + \alpha_D k^2\!\left(\delta q - \mathcal{H}\bar{q}_N\frac{\theta_m}{k^2}\right), \qquad \frac{\delta W_F}{W_F} = \frac{\frac{1}{2}h'_{\rm sync} + \theta_m}{3\mathcal{H}} + \mathcal{H}\frac{d\ln R_{F,\rm phys}}{dN}\frac{\theta_m}{k^2},$$
with $\bar{r}_b \equiv \frac{8\pi G}{3}\bar{\rho}_b$, adopting the comoving-slice closure $\Delta_{R,\rm com} = 0$ (uniform filtering radius on comoving constant-$\bar{R}_F$ slices) and the three Weyl-electric regulator shifts $\Delta(\text{mom}) = \frac{m_m k^2}{a^2}c_E(s' - \delta W)$, $\Delta(\delta W'') = \frac{1}{2}c_E k^2(\delta W - s')$, and $s'' \to [s'' + c_E(\delta W' + 2\mathcal{H}(\delta W - s'))]/(1 + c_E)$ (leaving $\delta\rho_{\rm eff}$, $\delta p_{\rm eff}$, $\sigma_{\rm eff}$, and tensors unchanged). Both symbolic linearization checks (residual $0$) and a numerical residual synchronous-gauge time-shift test ($\tau \to \tau + C/a$ across $z \in [0.1, 3.5]$) pass to $7.42\times 10^{-9}$ on $\delta q'$ and identically zero on the $c_E$ terms.

### Table 1. Structural Specification of the Five-Parameter Cosmic Levity Model

| Model Component | Specification | Verification |
| :--- | :--- | :--- |
| Free cosmological parameters | $k = 5$: $(\omega_b, \omega_c, \ln(10^{10} A_s), n_s, \tau_{\rm reio})$ | One fewer parameter than flat $\Lambda$CDM |
| Vacuum & IR mass scales | $\Lambda_{\rm eff} = 0$, no $M_{\rm RT}$, $\kappa \equiv 1$ | Dynamical charging scaled by $v_{\rm atom}$ and $T_0(z)$ |
| Atomic velocity scale | $v_{\rm atom} = c\sqrt{\mathrm{Ry}/m_p c^2} = 36.10\,\mathrm{km\,s^{-1}}$ | 1D proton thermal/virial dispersion at $k_B T = \mathrm{Ry}$ |
| Baryon filtering & collapse | Gnedin $M_F(z)$ ($R_F = \pi/k_F$), Walther $T_0(z)$ | General-kernel $\Delta Q_6 = +0.026$; Gauss/log-unif Laplace $+0.71 / +2.08$ |
| Order-parameter evolution | $(-\Box_{\rm ret} + 3\Theta\,u_m^\mu\nabla_\mu + 4\Theta^2)P = 4\Theta^2 p_F$ | Causal ($v_s = c$), overshoot $1.4\times 10^{-20}$ |
| Auxiliary principal symbol | Quadratic $p = 2$ (unit capacity), $c_E = 1/4$, $\alpha_D = 1/2$ | Distinct causal speeds $\{1, 0.894, 0.775, 0.707\}\,c$ |
| Linear perturbation system | Live synchronous-gauge $(\delta P, \delta W, s, \delta q, \psi_q)$ | Gauge residual $7.4\times 10^{-9}$, Bianchi $3.0\times 10^{-11}$ |

---

## 5. Gravitational-Wave Propagation and Standard Sirens

Neither the quadratic geometric coupling nor the Weyl-electric regulator contributes to transverse-traceless tensor perturbations on FLRW. Gravitational waves therefore propagate at exactly the speed of light ($c_T \equiv c$, satisfying GW170817 identically) with zero tensor mass and modified Hubble friction set by the Weyl-covariant expansion rate $3H(1 + \delta_M) = \Theta + 3u\cdot A$:
$$h'' + 2\mathcal{H}\bigl[1 + \delta_M(a)\bigr]h' + k^2 h = 0, \qquad \Xi(z) \equiv \frac{d_L^{\rm GW}(z)}{d_L^{\rm EM}(z)} = \exp\!\left[\int_{a_e}^{1}\delta_M(a)\,d\ln a\right].$$
Along the background, $\delta_M(a)$ obeys the exact nonlinear Riccati identity
$$\bigl[1 + w_{\rm eff}(a)\bigr]\Omega_{\rm eff}(a) = \frac{2}{3}\!\left[\frac{d\delta_M}{d\ln a} + (\varepsilon_H - 1)\delta_M - \delta_M^2\right],$$
verified to $1.08\times 10^{-10}$ on our locked trajectory, while direct integration of the second-order tensor ODE matches the integral identity for $\Xi(1)$ to relative error $7.06\times 10^{-5}$.

### Table 2. Locked Gravitational-Wave Distance Ratio $\Xi(z) = d_L^{\rm GW}/d_L^{\rm EM}$ ($c_T \equiv c$)

| Redshift $z$ | `0.0` | `0.1` | `0.3` | `0.5` | `0.8` | **`1.0`** | `1.5` | `2.0` | `3.0` | `5.0` | `10.0` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cosmic Levity ($k = 5$)** | `1.0000` | `0.9743` | `0.9363` | `0.9108` | `0.8872` | **`0.8776`** | `0.8648` | `0.8599` | `0.8571` | `0.8567` | `0.8566` |

At $z = 0$, the locked model predicts $\delta_M(0) = -0.2841$ ($2\delta_M(0) = -0.5682$) and **$\Xi(1) = 0.8776$** (spanning $0.878\text{--}0.890$ from post-reionization to unheated cold pre-reionization IGM). Over the finite fitting interval $z \in [0, 3]$, the Belgacem et al. (2018b, 2019a) template $\Xi_{\rm fit}(z) = \Xi_0 + (1 - \Xi_0)/(1 + z)^n$ fits the native curve with finite-interval parameters $\Xi_0 = 0.8466$ and $n = 2.20$ (maximum residual $0.0041$ on the continuous $z \in [0, 3]$ curve, $0.0036$ on Table 2 nodes $z \le 3$); at higher redshifts the template undershoots the native plateau ($\Xi_{\rm fit}(10) = 0.8474$ vs. native $\Xi(10) = 0.8566$, difference $0.0093$), so high-$z$ LISA forecasts should use the native $\Xi(z)$ curve rather than extrapolating $\Xi_0$. Matching $\Xi(1) = 0.8776$ onto LVK's flat-$\Lambda$CDM ($\Omega_m = 0.3065$) template $\alpha_M(z) = c_M / E^2(z)$ gives $c_M = -0.582$ (vs. $-0.568$ using the model's own $\Omega_{\rm eff}(z)$). Conditioning the five official LVK GWTC-4.0 v2 posterior chains (LIGO Scientific, Virgo, and KAGRA Collaborations 2026) on our cosmology's $H_0$ and transforming $(\Xi_0, n)$ draws to $\Xi(1)$, the baseline lies cleanly inside the conditional $68\%$ credible interval on two chains (`icarogw` dark $\Xi(1) \in [0.834, 1.258]$ and `icarogw` dark $c_M \in [-1.33, 1.38]$), sits right at the lower $68\%$ edge on `gwcosmo` dark $c_M \in [-0.59, 3.18]$ ($-0.582$), and lies within $0.002\text{--}0.009$ of the lower $68\%$ edge on `icarogw` spectral $[0.880, 1.448]$ and `gwcosmo` dark $[0.887, 1.678]$, while the unheated cold pre-reionization value $\Xi(1) = 0.8897$ lies inside the $68\%$ credible interval of all five chains.

---

## 6. Cosmological Data Analysis

### 6.1 Locked Six-Block Full-CMB Boltzmann Certification ($N = 11{,}875$)

We evaluate the five-parameter model natively in our modified `CLASS` solver (Blas, Lesgourgues & Tram 2011) against six cosmological likelihood blocks ($N = 11{,}875$, $\ln N = 9.3822$): Planck PR4 CamSpec TTTEEE (9,915 bins; Rosenberg, Gratton & Efstathiou 2022; nuisance parameters profiled via L-BFGS-B), Planck 2018 low-$\ell$ TT (28) and SimAll low-$\ell$ EE (28; Planck Collaboration 2020), ACT/Planck $\times$ unWISE $3\times 2$pt lensing (71; Farren et al. 2025), DESI DR2 BAO (13; DESI Collaboration 2025), and DES-Dovekie Type Ia supernovae (1,820; Popovic et al. 2026), fixing $Y_{\rm He}$ (BBN), $N_{\rm eff} = 3.044$, and $\Sigma m_\nu = 0.06\,\mathrm{eV}$. Alongside the profiled objective $Q_6$, we compute a hybrid nuisance-marginalized score $Q_{6,\rm marg}$ via 4-replica Sequential Monte Carlo (SMC) over the 36 ACT/Planck $\times$ unWISE survey nuisances (Monte Carlo standard error $0.056$ in $Q_6$).

![Figure 1. Baryonic Cosmic-Web Transition and Late-Time Expansion Turnover](figures/fig_v3_1_web_and_expansion.png)

> **Figure 1.** *Baryonic cosmic-web transition and locked five-parameter expansion history ($c_E = 0.25$, $\alpha_D = 0.5$).* **Left:** Linear Gnedin collapse fraction $p_F(z)$ (dashed orange), relativistic Cattaneo order field $P(z)$ (solid navy, zero overshoot), two-phase susceptibility $\chi(P) = 4P(1 - P)$ (solid teal, peaking at $z_{\rm pk} = 1.049$), and dimensionless charging rate $W_F(z) = \Theta R_{F,\rm phys}/v_{\rm atom}$ (dash-dotted purple). **Right:** Effective equation of state $w_{\rm eff}(z)$ crossing $-1$ at $z = 0.432$ ($w_{\rm eff}(0) = -0.853$, continuing smoothly to $-1.65$ at $z = 2$ with $\rho_{\rm eff} > 0$ throughout) and normalized relaxation density $\rho_{\rm eff}(z)/\rho_{\rm eff}(0)$ peaking $+8.76\%$ above today's value at $z = 0.432$.

Three internal checks confirm numerical convergence on the locked primary solution summarized in Table 3: an independent second optimization started far off the CMB acoustic-scale ridge converged to locked $Q_6 = 12674.100$ (spread $0.043$ in $Q_6$, identical derived observables); feeding the full native `CLASS` matter-power growth $P_m(k = 0.1\,h\,\mathrm{Mpc}^{-1}, z)^{1/2}$ back into $\sigma(M_F(z), z)$ shifts $Q_6$ by $-0.0001$; and turning off $(\delta P, \delta q, J_Q^\mu)$ perturbations on the identical background gives $Q_6 = 12673.542$ (a $+0.515$ perturbation shift concentrated in low-$\ell$ TT, with Planck PR4 CamSpec shifting by $+0.002$ and $3\times 2$pt by $+0.011$).

### Table 3. Primary Locked Six-Block Full-CMB Comparison ($N = 11{,}875$, $\ln N = 9.3822$; shifts $\Delta$ computed before two-decimal rounding)

| Quantity / Likelihood Block | Flat $\Lambda$CDM ($k = 6$) | **Cosmic Levity ($k = 5$)** | Shift ($\Delta$) |
| :--- | :---: | :---: | :---: |
| Planck PR4 CamSpec TTTEEE (9,915) | $10545.83$ | **$10541.94$** | **$-3.89$** |
| Planck low-$\ell$ TT (28) | $23.01$ | $24.04$ | $+1.04$ |
| Planck SimAll low-$\ell$ EE (28) | $397.35$ | **$395.79$** | **$-1.56$** |
| ACT/Planck $\times$ unWISE $3\times 2$pt (71) | $72.71$ | **$72.69$** | **$-0.02$** |
| DESI DR2 BAO (13) | $13.28$ | **$9.73$** | **$-3.55$** |
| DES-Dovekie SNe Ia (1,820) | $1634.54$ | **$1629.86$** | **$-4.68$** |
| **Total profiled $Q_6$** | **$12686.72$** | **$12674.06$** | **$-12.66$** |
| **Hybrid SMC-marginalized $Q_{6,\rm marg}$** | **$12736.12$** | **$12723.24 \pm 0.06$** | **$-12.89$** |
| **Raw $\Delta\mathrm{BIC}_6$ ($\Delta Q_6 + \Delta k\ln N$)** | **$0.00$** | **$-22.05$** (`-22.27` marg) | **$-22.05$** |
| Derived $H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$ / $r_d\ [\mathrm{Mpc}]$ | $68.09$ / $147.74$ | **$67.61$** / **$147.41$** | $-0.48$ / $-0.33$ |
| Derived $S_8$ / $\sigma_8$ | $0.8149$ / $0.8098$ | **$0.8321$** / **$0.8164$** | $+0.0172$ / $+0.0066$ |
| Derived $w_{\rm eff}(0)$ / $z_{w=-1}$ / $z_{\rm accel}$ | $-1.000$ / — / $0.661$ | **$-0.8526$** / **$0.432$** / **$0.757$** | $+8.76\%$ peak |
| Derived $\Xi(1)$ / $\delta_M(0)$ | $1.0000$ / $0.0000$ | **$0.8776$** / **$-0.2841$** | $-12.2\%$ GW distance |

### 6.2 Locked Supernova-Catalog Swaps and Supernova-Free Evaluation

To confirm that the improvement over flat $\Lambda$CDM is not driven by any single supernova compilation, Table 4 evaluates both models at their locked DES-Dovekie endpoints across DES-Dovekie (1,820 SNe), Pantheon+ ($z > 0.01$, 1,590 SNe; Brout et al. 2022), Union3 (22 distance nodes; Rubin et al. 2025), and with **all supernovae removed** (5-block CMB + lensing + DESI DR2 BAO only).

### Table 4. Locked-Endpoint Supernova-Catalog Swaps and Supernova-Free 5-Block Comparison

| Dataset Combination | Flat $\Lambda$CDM ($k = 6$) | **Cosmic Levity ($k = 5$)** | $\Delta Q$ vs. $\Lambda$CDM |
| :--- | :---: | :---: | :---: |
| **Full 6-block (+ DES-Dovekie, 1,820 SNe)** | $12686.72$ | **$12674.06$** | **$-12.66$** |
| **Full 6-block (+ Pantheon+, 1,590 SNe)** | $12457.51$ | **$12447.49$** | **$-10.02$** |
| **Full 6-block (+ Union3, 22 nodes)** | $11080.18$ | **$11067.04$** | **$-13.14$** |
| **No supernovae (5-block CMB + lensing + DESI DR2)** | $11052.18$ | **$11044.20$** | **$-7.99$** |

At the locked endpoints, the CMB + lensing + DESI DR2 combination alone prefers the five-parameter model by $\Delta Q_5 = -7.99$, and each joint six-block combination retains a preference of $10.0\text{--}13.1$ in $\chi^2$ (with supernova-only contributions of $-4.68$ for DES-Dovekie, $-2.03$ for Pantheon+, and $-5.15$ for Union3).

![Figure 2. Parameter-Free Standard-Siren Prediction and Multi-Block Concordance](figures/fig_v3_2_sirens_and_blocks.png)

> **Figure 2.** *Parameter-free gravitational-wave propagation and locked multi-block concordance.* **Left:** Locked standard-siren distance ratio $\Xi(z) = d_L^{\rm GW}/d_L^{\rm EM}$ ($\Xi(1) = 0.878$, warm-to-cold pre-reionization band $0.878\text{--}0.890$, $c_T \equiv c$), compared with General Relativity ($\Xi \equiv 1$), LVK GWTC-4.0 v2 `icarogw` dark sirens ($68\%$ CI), and Einstein Telescope + EM forecast precision ($\sigma \simeq 0.8\%$). **Right:** Per-block $\Delta Q_6$ breakdown relative to locked flat $\Lambda$CDM (five of six blocks improved) alongside locked supernova-free ($-7.99$), Pantheon+ ($-10.02$), and Union3 ($-13.14$) joint totals.

### 6.3 Subhorizon General Relativity, Linear Growth, and External Pulls

Extracting the absolute Poisson couplings $\mu_{\rm abs} \equiv -k^2\Psi/(4\pi G a^2\bar{\rho}_m\Delta_m)$, $\Sigma_{\rm abs} \equiv -k^2(\Phi+\Psi)/(8\pi G a^2\bar{\rho}_m\Delta_m)$, and $\eta_{\rm abs} \equiv \Phi/\Psi$ directly from field-interpolated $(\Phi, \Psi, \Delta_m)$ (for total CDM, baryons, and massive-neutrino comoving $\Delta_m$, validated to $1.000000$ on unmodified `CLASS` $\Lambda$CDM and satisfying $\Sigma_{\rm abs} = \mu_{\rm abs}(1+\eta_{\rm abs})/2$ to $2.2\times 10^{-16}$ across all rows) confirms asymptotic scalar-sector GR recovery to $\sim 10^{-5}$ at $k = 0.1\,\mathrm{Mpc}^{-1}$ (and $\sim 10^{-3}$ at $k = 0.01\,\mathrm{Mpc}^{-1}$, $z = 0$) while isolating the horizon-scale action of $c_E$:

### Table 5. Absolute Native `CLASS` Poisson Couplings at $z = 0$ ($c_E = 0.25$ vs. $c_E = 0.00$)

| Comoving $k\ [\mathrm{Mpc}^{-1}]$ | $\mu_{\rm abs}$ ($c_E = 0.25$) | $\Sigma_{\rm abs}$ ($c_E = 0.25$) | $\eta_{\rm abs}$ ($c_E = 0.25$) | $\mu_{\rm abs}$ ($c_E = 0.00$) | $\Sigma_{\rm abs}$ ($c_E = 0.00$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.001` (horizon / ISW) | $0.8197$ | $0.9717$ | $1.3709$ | $0.9136$ | $1.0063$ |
| `0.003` | $0.9883$ | $0.9978$ | $1.0191$ | $0.9887$ | $0.9982$ |
| `0.010` | $0.99903$ | $0.99980$ | $1.00154$ | $0.99914$ | $0.99987$ |
| `0.050` (RSD / lensing) | $0.99996$ | $0.99999$ | $1.00006$ | $0.99996$ | $0.99999$ |
| **`0.100` (RSD / lensing)** | **$0.999989$** | **$0.999997$** | **$1.000015$** | **$0.999991$** | **$0.999998$** |
| `0.200` (quasi-linear) | $0.999997$ | $0.999999$ | $1.000004$ | $0.999998$ | $1.000000$ |

Across the seven spectroscopic redshift-space distortion (RSD) bins of Alam et al. (2021) (6dFGS, Beutler et al. 2012; SDSS MGS, Howlett et al. 2015; BOSS DR12 $z = 0.38, 0.51$, Alam et al. 2017; eBOSS DR16 LRG/ELG/QSO; consistent with DESI full-shape clustering, DESI Collaboration 2024), accounting for the published correlation ($\rho_{12} = 0.483$) between the partially overlapping BOSS DR12 $z = 0.38$ and $0.51$ slices gives $\chi^2 = 6.02$ vs. $6.52$ for flat $\Lambda$CDM ($\Delta\chi^2 = -0.51$; a strictly non-overlapping six-point subset dropping $z = 0.51$ gives $5.53$ vs. $6.07$, $\Delta\chi^2 = -0.54$, and adding the independent correlation-function peculiar-velocity measurements of Turner et al. 2023 and Lai et al. 2023 shifts the seven-point diagonal comparison by $\Delta\chi^2 = -0.31$). Because pre-recombination sound-horizon physics is unchanged ($r_d = 147.41\,\mathrm{Mpc}$ vs. $147.74\,\mathrm{Mpc}$; Knox & Millea 2020), fixed-prediction pulls against external late-time probes (evaluated using external measurement uncertainties alone, before propagating five-parameter model posterior widths) follow the standard inverse-ladder pattern: $H_0 = 67.61\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$ gives a $-5.22\sigma$ fixed-prediction pull from SH0ES ($73.04 \pm 1.04$, vs. $-4.76\sigma$ for $\Lambda$CDM; Riess et al. 2022; consistent with JWST CCHP TRGB/JAGB; Freedman et al. 2025), $S_8 = 0.8321$ gives fixed-prediction pulls of $+1.07\sigma$ from KiDS-Legacy ($0.815^{+0.016}_{-0.021}$; Wright et al. 2025) and $+3.59\sigma$ from DES Y6 ($0.789 \pm 0.012$, vs. $+2.16\sigma$ for $\Lambda$CDM; Abbott et al. 2026; cf. DES Y3, Abbott et al. 2022), and all four low-$z$ peculiar-velocity surveys combined (including the 2M++-sharing Boruah et al. 2020 and Said et al. 2020 points where $\Lambda$CDM sits at $+3.3\sigma$) give $\Delta\chi^2 = +3.21$ relative to $\Lambda$CDM.

![Figure 3. Linear Growth Rate and Absolute Subhorizon General-Relativity Recovery](figures/fig_v3_3_mg_and_rsd.png)

> **Figure 3.** *External linear growth-rate audit and absolute native `CLASS` Poisson couplings.* **Left:** Predicted $f\sigma_8(z)$ (solid navy, 7-pt BOSS-covariance RSD $\chi^2 = 6.02$) vs. locked flat $\Lambda$CDM (dashed slate, $\chi^2 = 6.52$) against seven spectroscopic RSD bins and four low-redshift peculiar-velocity surveys. **Right:** Absolute field-interpolated deviations $|\mu_{\rm abs}(k, 0) - 1|$ and $|\Sigma_{\rm abs}(k, 0) - 1|$ across $k \in [10^{-3}, 0.2]\,\mathrm{Mpc}^{-1}$ comparing $c_E = 0.25$ and $c_E = 0.00$, verifying $k^{-2}$ causal suppression to $\sim 10^{-5}$ at $k = 0.1\,\mathrm{Mpc}^{-1}$ while isolating the ultra-large-scale ($k \sim 0.001\,\mathrm{Mpc}^{-1}$) ISW action of $c_E$.

---

## 7. Robustness, Model-Selection Accounting, and Far-Future Evolution

### 7.1 Filtering-Mass and Filtering-Kernel Robustness

Two direct tests quantify sensitivity to the linear baryon-filtering prescription at strictly fixed $\kappa \equiv 1$:

- **Factor-of-four filtering-mass bracket ($0.5\times, 1.0\times, 2.0\times\,M_F$ in locked six-block `CLASS`):**
  - $0.5\times M_F$: $Q_6 = 12673.636$ ($\Delta Q_6 = -13.09$, $-0.422$ vs. $1\times M_F$; $\ln(10^{10} A_s) = 3.0382$, $\tau = 0.0522$, $H_0 = 67.31$),
  - $1.0\times M_F$: $Q_6 = 12674.057$ ($\Delta Q_6 = -12.66$; $\ln(10^{10} A_s) = 3.0378$, $\tau = 0.0526$, $H_0 = 67.61$),
  - $2.0\times M_F$: $Q_6 = 12676.532$ ($\Delta Q_6 = -10.19$, $+2.475$ vs. $1\times M_F$; $\ln(10^{10} A_s) = 3.0400$, $\tau = 0.0537$, $H_0 = 67.93$).
- **Exact general growth-dependent Gnedin (2000) filtering kernel:** Replacing the matter-era simplification in Eq. (7) with Gnedin's general linear filtering ODE $y_{NN} + (2 + \varepsilon_H)y_N = \frac{3}{2}\Omega_m(a) D_+(a)/k_{J,\mathrm{com}}^2(a)$ ($y \equiv D_+/k_F^2$) coupled self-consistently to our accelerating background shifts $M_F(z)$ by $-0.5\%$ at $z = 5$, $-1.3\%$ at $z = 2$, $-4.1\%$ at $z = 1$, $-8.6\%$ at $z = 0.5$, and $-20.5\%$ at $z = 0$. At fixed Table 7 parameters in six-block `CLASS`, the self-compensation of $R_{F,\rm phys} \propto M_F^{1/3}$ limits the response to $H_0 = 67.58$ (vs. $67.61$), $w_{\rm eff}(0) = -0.8523$, $\Xi(1) = 0.8777$, $z_{\rm pk} = 1.054$, and **$\Delta Q_6 = +0.026$** ($\Delta Q_6 = -12.63$ vs. $\Lambda$CDM).

Because $R_{F,\rm phys} \propto M_F^{1/3}$ automatically offsets the delayed collapse redshift of heavier halos, $\ln(10^{10} A_s)$ shifts by at most $0.0022$ ($0.2\%$ in $A_s$) across the $4\times$ mass swing, yielding a shallow quadratic profile $Q'(0) = 2.09$, $Q''(0) = 4.274$ ($\sigma(\ln M_F) = 0.684$). Under a Gaussian prior of width $\sigma_{\rm pr} = \ln 2$ centered on $1\times M_F$, the conservative width-only Laplace charge $\ln(1 + \frac{1}{2}Q''\sigma_{\rm pr}^2)$ is **`+0.71`** (including the measured slope lowers it to `+0.45`); under the wider log-uniform prior on $[1/8, 16]$ used in our earlier $k = 6$ release, the width-only Laplace charge is **`+2.08`** (including the measured slope and finite prior bounds in the same quadratic approximation lowers it to `+1.59` relative to $1\times M_F$, vs. `+2.26` in the earlier $k = 6$ release). By comparison, a simpler constant-rate charging law without the geometric-atomic factor $W_F = \Theta R_{F,\rm phys}/v_{\rm atom}$ yields a much steeper mass profile ($\sigma(\ln M_F) = 0.040$, degrading by $+274$ to $+299$ in three-block background emulation across $0.5\times\text{--}2\times M_F$: Laplace charge $+5.71$ Gaussian / $+7.76$ log-uniform, and shifting $H_0$ to $\approx 108$ at fixed densities or $92.6\text{--}95.5$ in six-block evaluation on cold pre-reionization gas).

### 7.2 Pre-Reionization IGM Thermal History and Regulator Sensitivity

Replacing the post-reionization $6000\,\mathrm{K}$ floor above $z_{\rm re}(\tau)$ with physical cold neutral pre-reionization gas reveals both genuine robustness at the two thermal extremes and an explicit astrophysical systematic bracket across intermediate halo-cooling floors:

- **Unheated adiabatic pre-reionization gas at strictly fixed $\kappa \equiv 1$ (locked six-block $k = 5$):** Achieves **$Q_6 = 12673.959$ ($\Delta Q_6 = -12.76$, $\Delta Q_{6,\rm marg} = -12.86$, $H_0 = 67.30$, $S_8 = 0.8294$, $\Xi(1) = 0.8897$, DESI $= 8.88$)**—slightly improving on the post-reionization baseline while moving $\ln(10^{10} A_s)$ by only $+0.0042$ ($0.4\%$) and keeping $\tau = 0.0544$ and low-$\ell$ EE $= 396.00$ firmly anchored.
- **Intermediate pre-reionization halo floors (six-block free-$\kappa$ vs. fixed-$\kappa$ check):** Because the source scales as $W_F\cdot dP/dN$, intermediate pre-reionization thresholds concentrate extra collapse inside the high-$W_F$ $z \sim 6\text{--}12$ window. Floating $\kappa$ ($k = 6$) across all four thermal histories in six-block `CLASS` gives $\Delta Q_6 = -12.66$ (post-reionization baseline, $\hat{\kappa} \approx 1.00$), $-13.03$ (unheated cold gas, $\hat{\kappa} = 1.029$), $-12.31$ (cold gas with Tseliakhovich & Hirata 2010 streaming velocity $v_{bc}$, $\hat{\kappa} = 0.946$), and $-12.40$ (cold gas with a Barkana & Loeb 2001 $T_{\rm vir} = 10^4\,\mathrm{K}$, $5.8\times 10^7 M_\odot$ atomic-cooling halo floor at $z = 6$, $\hat{\kappa} = 0.907$). The factor $W_F$ thus compresses pre-reionization normalization uncertainty from a factor of $2\text{--}4\times$ down to a $-9\%$ to $+3\%$ spread in $\hat{\kappa}$. Conversely, holding $\kappa \equiv 1$ strictly fixed on the intermediate cold + $v_{bc}$ and atomic-cooling floors at fixed $\tau$ requires a $-0.039$ to $-0.061$ shift in $\ln(10^{10} A_s)$ to preserve $\theta_*$ (degrading $\theta_*$-matched $Q_6$ by $+76$ and $+191$ before full 5D re-optimization); resolving this remaining $-9\%$ to $+3\%$ normalization bracket requires calibrating $p_F(z)$ directly from radiation-hydrodynamic simulations.
- **Weyl-electric regulator $c_E$ sensitivity:** Evaluating our promoted five-parameter law across $c_E \in \{0.0, 0.1, 0.25, 0.5\}$ at $\alpha_D = 0.5$ in live six-block `CLASS` shows a gentle downward slope $dQ_6/dc_E = -0.76$ ($Q_6 = 12674.23 \to 12673.85$), concentrated almost entirely in low-$\ell$ TT ($24.21 \to 23.84$ via gentler $k \sim 0.001\,\mathrm{Mpc}^{-1}$ late-ISW decay) while leaving Planck PR4 CamSpec ($10541.99$), $3\times 2$pt ($72.70$), and $S_8$ ($0.8321$) invariant. Because $c_E$ is not inert in low-$\ell$ TT, we fix $(c_E, \alpha_D) \equiv (1/4, 1/2)$ by pre-specified convention rather than fitting it.

### 7.3 Transparent Model-Selection and Look-Elsewhere Accounting

Although the five-parameter closure contains zero free dark-energy parameters, this law and its parameter-free fit were obtained after repeated theoretical derivations and empirical tests across our research program—including a structured 30-candidate first-principles charging-law sweep and selection of Weyl weight $w = 3$ among integer weights $w \in \{2, 3, 4\}$—and setting $\kappa \equiv 1$ is conditional on natural $O(1)$ normalization conventions ($\Theta = 3H$, $R_F = \pi/k_F$, $v_{\rm atom} = \sqrt{\mathrm{Ry}/m_p}$, and $\tau_{\rm rel} = (2\Theta)^{-1}$ / order-equation pole at $-6H$). To keep statistical accounting completely transparent, Table 6 displays the raw $k = 5$ BIC alongside explicit discovery trial charges, both filtering-mass priors (Gaussian $\sigma = \ln 2$ and wider log-uniform $[1/8, 16]$), the conservative $k = 6$ free-$\kappa$ consistency benchmark, and our earlier $k = 6$ fixed-$M_{\rm RT}$ release ($\Delta Q_6 = -13.52$).

### Table 6. Model-Selection and Look-Elsewhere Accounting ($N = 11{,}875$, $\ln N = 9.3822$)

| Accounting Convention | Raw $\Delta\mathrm{BIC}_6$ | Gauss $M_F$ ($+0.71$) | Log-Unif $M_F$ ($+2.08$) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Five-parameter law ($k = 5$, $\kappa \equiv 1$, unpenalized)** | **$-22.05$** ($-22.27$ marg) | **$-21.34$** ($-21.56$) | **$-19.97$** ($-20.19$) | Zero DE params ($\Lambda_{\rm eff}=0$, no $M_{\rm RT}$) |
| + 30-candidate charging-law sweep ($+2\ln 30 = +6.80$) | $-15.24$ | **$-14.54$** | **$-13.16$** | Penalizes the first-principles sweep |
| + Separate weight selection $w \in \{2, 3, 4\}$ ($+2\ln 3 = +2.20$) | $-13.05$ | **$-12.34$** | **$-10.97$** | Adds discrete charge for weight $-3$ |
| Consistency benchmark: free $\kappa$ ($k = 6$, $\Delta k = 0$) | $-12.66$ ($-12.89$ marg) | **$-11.96$** ($-12.18$) | **$-10.58$** ($-10.81$) | $\hat{\kappa} \in [0.907, 1.029]$ across 4 IGM histories |
| Joint sensitivity: free $\kappa$ + sweep + weight ($k = 6$, $+9.00$) | $-3.66$ | $-2.96$ | $-1.58$ | Simultaneous normalization + selection sensitivity |
| Archived `v2.2` fixed-$M_{\rm RT}$ model ($k = 6$, $\Delta k = 0$) | $-13.52$ ($-13.59$ marg) | $-12.72$ | $-11.27$ ($+2.25$ prior) | Fits $0.86$ better with one extra param; $a\approx 3$ EFT cutoff |

Under the individual accounting scenarios in Table 6—whether applying explicit trial charges ($-12.34$ to $-14.54$ under the Gaussian $M_F$ prior, or $-10.97$ to $-13.16$ under the wider log-uniform prior) or treating $\kappa$ as a free $O(1)$ parameter ($-11.96$ / $-10.58$)—the model retains a strong $\Delta\mathrm{BIC}_6 \approx -10.6$ to $-14.5$ preference over flat $\Lambda$CDM. Simultaneously combining a free normalization $\kappa$ with both discrete selection charges weakens this illustrative sensitivity to $\Delta\mathrm{BIC}_6 \approx -3.66$ ($-2.96$ carrying over the Gaussian $M_F$ charge), underscoring the importance of future joint Bayesian evidence calculations and pre-registered hydrodynamic calibration of $\kappa \equiv 1$. Once frozen here at $\kappa \equiv 1$, all future out-of-sample datasets test it with zero free dark-energy parameters and zero look-elsewhere penalty.

### 7.4 Far-Future Background Evolution and Out-of-Sample Falsification

In the source-free future limit ($\dot{P} \to 0$), the autonomous background system for $(\delta_M, 3q/H^2)$ possesses a fixed point at **exact General-Relativistic de Sitter space** $(\delta_M, 3q/H^2) = (0, 3)$ with Jacobian eigenvalues $\lambda_\pm = -\frac{3}{2} \pm \frac{1}{2}\sqrt{21 - 6w}$—a linear attractor **only for Weyl weight $w > 2$** (marginal at $w = 2$, saddle for $w < 2$). At $w = 3$, $\delta_M(a)$ decays as $a^{-0.634} \to 0$. Stiff `Radau` background integration directly from the locked endpoint to $a = 1000$ (under both held-$T_0$ and monotonic-$p_F$ extrapolations) shows no background instability across the integrated range: subhorizon tensor damping stays strictly positive ($\min(1 + \delta_M) = +0.6384$ near $a \approx 2.1$, rising to $0.9879$ at $a = 1000$), anisotropic-shear damping stays strictly above $2H$ ($\min(3 + 2\delta_M) = +2.2768$, rising to $2.9757$, removing the $a \approx 3\text{--}4$ instabilities of linear nonlocal `RT` gravity; Zhou, Tian & Zhu 2026), the Hubble rate decreases monotonically everywhere ($\varepsilon_H < 0$, relaxing smoothly to $-0.0200 \to 0^-$, so the apparent-horizon area entropy $S_A = \pi/(GH^2)$ increases monotonically along the tested trajectory), and the background asymptotes smoothly toward General-Relativistic de Sitter ($\delta_M(1000) = -0.0121 \to 0$, $w_{\rm eff}(1000) = -0.9867 \to -1$). Because the asymptotic limit has $A_\mu \to 0$, the limiting state approaches the boundary of the regulated EFT domain where $\hat{u}_\mu = A_\mu/\sqrt{-A^2}$ becomes singular; a regular extension of the regulator at $A_\mu \to 0$ and a global phase-space Lyapunov proof remain open problems (Section 8).

![Figure 4. Filtering-Mass and Pre-Reionization Robustness and Far-Future Background Evolution](figures/fig_v3_4_robustness_and_future.png)

> **Figure 4.** *Astrophysical robustness and far-future background evolution.* **Left:** Locked $k = 5$ ($\kappa \equiv 1$) six-block $\Delta Q_6$ across the $0.5\times\text{--}2.0\times M_F$ bracket and unheated cold pre-reionization gas ($-12.76$), separated by the dashed line from the free-$\kappa$ ($k = 6$) pre-reionization thermal suite ($\Delta Q_6 \in [-12.31, -13.03]$, $\hat{\kappa} \in [0.907, 1.029]$). **Right:** Stiff `Radau` background evolution from $a = 1$ to $a = 1000$ from the locked endpoint, confirming $1 + \delta_M \ge +0.638 > 0$, $3 + 2\delta_M \ge +2.277 > 2$, monotonically decreasing $H$ ($\varepsilon_H < 0 \to 0^-$), and smooth relaxation toward General-Relativistic de Sitter space ($w_{\rm eff} \to -1$, $\delta_M \to 0$).

Four frozen, zero-free-parameter predictions can falsify this framework on upcoming data:
1. **Standard sirens (LVK O4/O5, LISA, Einstein Telescope, Cosmic Explorer):** $\Xi(1) = 0.8776$ ($c_T \equiv c$; $0.878\text{--}0.890$ across warm/cold reionization; native plateau $\Xi(10) = 0.8566$, finite-$z \le 3$ template parameters $\Xi_0 = 0.847, n = 2.20$, LVK flat-$\Lambda$CDM $c_M = -0.582$). Measuring $\Xi(1) = 1.00 \pm 0.02$ rules out the theory decisively; published LISA + EM ($1\text{--}4\%$ on $\Xi_0$; Belgacem et al. 2019b) and Einstein Telescope + EM ($\sim 0.8\%$; Belgacem et al. 2018b) forecasts separate a $\sim 14\text{--}15\%$ distance deficit from General Relativity at $4\text{--}19\sigma$ (final forecasts should propagate the native $\Xi(z)$ curve).
2. **Stage-IV expansion history (DESI 5-year, Euclid, Rubin, Roman):** Predicts $w_{\rm eff}(0) = -0.853$, $w_{\rm eff} = -1$ crossing and $+8.76\%$ relaxation-density peak at $z = 0.432$, and acceleration onset at $z = 0.757$ with zero dark-energy parameters.
3. **Subhorizon vs. ultra-large-scale clustering (Euclid, LSST, SPHEREx):** Asymptotic scalar-sector General Relativity with deviations of $\sim 10^{-5}$ at $k = 0.1\,\mathrm{Mpc}^{-1}$ ($\mu_{\rm abs} = 0.999989$, $\Sigma_{\rm abs} = 0.999997$ at $z = 0$) and $\sim 10^{-3}$ at $k = 0.01\,\mathrm{Mpc}^{-1}$, shifting downward only at ultra-large horizon scales ($k \sim 0.001\,\mathrm{Mpc}^{-1}$).
4. **Hydrodynamic calibration of $p_F(z)$:** Replacing analytic Doroshkevich / Lee–Shandarin one-axis collapse + Gnedin $M_F(z)$ with collapsed baryonic fractions measured directly in radiation-hydrodynamic simulations (IllustrisTNG, Pillepich et al. 2018; CAMELS, Villaescusa-Navarro et al. 2021; THESAN, Kannan et al. 2022) provides a parameter-free test of $\kappa \equiv 1$ and resolves the remaining $-9\%$ to $+3\%$ pre-reionization IGM normalization spread.

---

## 8. Domain of Validity and Open Problems

Four explicit boundaries define what has been established and what remains open:

1. **Coarse-grained macroscopic effective field theory, hyperbolicity, and $A_\mu \to 0$ boundary:** The field equations operate as a coarse-grained mean-field effective theory on expanding cosmological scales well above $R_F$ ($\Theta > 0$, timelike $A_\mu \neq 0$, where $\hat{u}_\mu$ is smooth and local $\Theta$-damping is positive). Furthermore, while the trace-free metric sector is Weyl-covariant uniquely at unit capacity and $u_m^\mu(\nabla_\mu - 3A_\mu)q$ is the weight $-3$ Weyl-covariant derivative, the full theory is not Weyl-invariant (the trace equation, bare $\Theta$, $\tau_{\rm rel} = (2\Theta)^{-1}$, $\Box P$, and $\nabla q$ are not covariant). Three mathematical tasks remain open: constructing a common positive symmetrizer for the full nonlinear metric-plus-matter-plus-auxiliary system beyond the frozen $(A_\mu, q, J_Q^\mu)$ principal symbol, analyzing the generic-background principal symbol of the regular matter-frame regulator completion $T_{\mu\nu}^E = c_E(u_{m,\mu} u_m^\alpha F_{\alpha\nu} + u_{m,\nu} u_m^\alpha F_{\alpha\mu})$ (which removes the $A_\mu \to 0$ division singularity while preserving FLRW and linear cosmological predictions identically; proving global phase-space attraction and all-sector perturbative stability of the de Sitter limit likewise remains open), and deriving the effective law—including why it selects $v_{\rm atom} = \sqrt{\mathrm{Ry}/m_p}$ (rather than $\sqrt{2\mathrm{Ry}/m_p}$) and weight $w = 3$—from a microscopic Schwinger–Keldysh (*in-in*) ultraviolet completion alongside a matched weak-field AU-scale Solar-System calculation.
2. **Pre-reionization IGM and hydrodynamic baryon fraction:** Analytic pre-reionization halo floors introduce a $-9\%$ to $+3\%$ spread in $\hat{\kappa}$ ($0.907\text{--}1.029$) and alter the $\kappa \equiv 1$ fit on intermediate floors. Direct calibration of $p_F(z)$, its overdensity response $b_F(z)$, and any comoving filtering-radius perturbation $\Delta_{R,\rm com}$ against cosmological radiation-hydrodynamics is the highest-priority astrophysical follow-up.
3. **External $S_8$, low-$z$ PV, and local $H_0$ pulls:** Like all late-time mechanisms leaving pre-recombination sound-horizon physics untouched ($r_d = 147.41\,\mathrm{Mpc}$), the model leaves the SH0ES $H_0$ discrepancy ($-5.22\sigma$ fixed-prediction pull) and DES Y6 $S_8$ offset ($+3.59\sigma$ fixed-prediction pull) unresolved.
4. **Full 5D Boltzmann MCMC and nested sampling:** Our locked six-block evaluation uses dual-start Boltzmann optimization with 4-replica SMC lensing nuisance marginalization (standard error $0.056$ in $Q_6$); full 5D Boltzmann MCMC posteriors (enabling posterior-inclusive external tension metrics) and continuous nested-sampling evidences remain for future work.

---

## 9. Conclusions

We have constructed and tested a five-parameter, causal realization of Cosmic Levity that accounts for late-time cosmic acceleration with zero cosmological constant ($\Lambda_{\rm eff} = 0$) and zero fitted dark-energy parameters. Driven by ordinary baryonic cosmic-web reorganization governed by the measured IGM thermal history and scaled against hydrogen's atomic velocity dispersion ($v_{\rm atom} = 36.10\,\mathrm{km\,s^{-1}}$), and balanced by a self-regulating geometric memory vector, the model improves on six-parameter flat $\Lambda$CDM across six cosmological likelihood blocks ($N = 11{,}875$) by $\Delta Q_6 = -12.66$ ($\Delta Q_{6,\rm marg} = -12.89$; raw $\Delta\mathrm{BIC}_6 = -22.05$, $-21.34$ / $-19.97$ with Gaussian / log-uniform filtering-mass Laplace charges, and $-12.34$ to $-14.54$ / $-10.97$ to $-13.16$ under explicit trial-factor charges). The locked-endpoint joint preference persists across Pantheon+ ($-10.02$), Union3 ($-13.14$), and supernova-free data ($-7.99$), survives replacement of the matter-era filtering kernel by Gnedin's general growth-dependent kernel ($\Delta Q_6 = +0.026$), holds at strictly fixed $\kappa \equiv 1$ on both post-reionization ($-12.66$) and unheated cold pre-reionization gas ($-12.76$) (and across all four pre-reionization IGM histories with $\hat{\kappa} \in [0.907, 1.029]$), recovers scalar-sector General Relativity to $\sim 10^{-5}$ at $k = 0.1\,\mathrm{Mpc}^{-1}$, and evolves without background instability to $a = 1000$ toward a General-Relativistic de Sitter state. Frozen here with zero free dark-energy parameters, its quantitative predictions—$\Xi(1) = 0.878$, $w_{\rm eff}(0) = -0.853$, $z_{w=-1} = 0.432$, and subhorizon $\mu \simeq \Sigma \simeq 1$—can be tested decisively by next-generation standard sirens and Stage-IV cosmological surveys.

---

## Appendix A. Complete Perturbation System, Initial Conditions, and Closures

For full independent reproducibility of our modified `CLASS` binary (`sf_mode == 12`, $c_E = 1/4$, $\alpha_D = 1/2$), this appendix records the exact initial data, complete synchronous-gauge perturbation equations, active/inactive source switching, and perturbation closures.

### Table A.1. Background and Linear Perturbation Initial Conditions

| Sector / Quantity | Exact Specification | Verification / Convergence |
| :--- | :--- | :--- |
| Integration start epoch | $a_{\rm ini} = 10^{-4}$ ($N_{\rm ini} = -9.2104$, $z_{\rm ini} = 10^4$) | Shifting $a_{\rm ini} \in [10^{-4}, 10^{-3}]$ changes $H_0$ by $\le 6.1\times 10^{-3}$, $w_{\rm eff}(0)$ by $\le 3.5\times 10^{-5}$, $\Xi(1)$ by $\le 1.7\times 10^{-5}$ |
| Retarded zero-mode background | $\bar{W}(a_{\rm ini}) = \bar{W}'(a_{\rm ini}) = \bar{q}(a_{\rm ini}) = 0$; $P(a_{\rm ini}) = p_F(a_{\rm ini})$, $P_N(a_{\rm ini}) = 0$ | Eliminates homogeneous charge and auxiliary-vector modes identically |
| Linear growth initial data | $D(a_{\rm ini}) = \frac{2}{3}a_{\rm eq}(1 + \frac{3}{2}a_{\rm ini}/a_{\rm eq})$, $D_N(a_{\rm ini}) = a_{\rm ini}$ | Matches radiation-to-matter analytical growing mode |
| Early onset ramp `tap_q` | Smooth $C^2$ quintic $t^3(10 - 15t + 6t^2)$ on $t = \ln(a/a_{\rm ini})/0.25 \in [0, 1]$, unity for $\Delta N \ge 0.25$ | Eliminates start-step spline transients while remaining identically $1$ for $z \le 7800$ |
| Auxiliary perturbations | $\delta P = \delta P' = \delta W = \delta W' = s = s' = \delta q = \psi_q = 0$ at `CLASS` initial $\tau_{\rm ini}$ | Zero homogeneous incoming waves on subhorizon scales |
| $A_\mu = 0$ regulator guard | $c_E$ shifts apply linearly in $(\delta W, s')$ from the timelike FLRW background ($\hat{u}_\mu = (-a, \mathbf{0})$); $\delta W = s = 0$ identically until $a \ge a_{\rm ini}$ | Well-defined at every finite integration step (for $a \to \infty$, see Section 8 item 1) |

In synchronous gauge (Ma & Bertschinger 1995; metric potentials $h_{\rm sync}, \eta$, shear $\alpha = (h'_{\rm sync} + 6\eta')/(2k^2)$, $\mathcal{H}\phi = -\frac{M_2}{3}\bar{W}$, $m_m = M_2/9$, $\bar{r}_b = \frac{8\pi G}{3}\bar{\rho}_b$, and $\theta_m, \Delta_m$ the CDM + baryon velocity divergence and comoving density contrast used in the perturbation source frame—while massive neutrinos enter the total-matter `cdm + b + ncdm[0]` Poisson diagnostic separately), the eight-variable perturbation system evolves $(\delta P, \delta P', \delta W, \delta W', s, s', \delta q, \psi_q \equiv a\nabla_\mu J_Q^\mu)$ with effective stress-energy components
$$\begin{aligned} \delta\rho_{\rm eff} &= \delta q + \frac{2 m_m}{a^2}(\delta W' - \mathcal{H}\delta W), \\ \delta p_{\rm eff} &= -\delta q - \frac{m_m}{a^2}\!\left[2\mathcal{H}(1 - 2\phi)\delta W + \frac{2}{3}k^2 s + \frac{1}{3}h'_{\rm sync}\bar{W}\right], \end{aligned}$$
$$\begin{aligned} (\bar{\rho}_{\rm eff} + \bar{p}_{\rm eff})\theta_{\rm eff} &= \frac{m_m k^2}{a^2}\!\left[\delta W + s' - 2\mathcal{H}(1 - \phi)s + c_E(s' - \delta W)\right], \\ (\bar{\rho}_{\rm eff} + \bar{p}_{\rm eff})\sigma_{\rm eff} &= \frac{4 m_m k^2}{3 a^2}(s + \alpha\bar{W}), \end{aligned}$$
where all densities above are in `CLASS` units ($8\pi G/3 \to 1/3$ normalization matching Eq. 9). Defining $\delta\Theta/\Theta = (\frac{1}{2}h'_{\rm sync} + \theta_m)/(3\mathcal{H})$, $\bar{f}_{\rm lag} = 36\mathcal{H}^2(\bar{P} - \bar{p}_F)$, and $\mathcal{H}\Phi_p = (\mathcal{H}\phi)'$, the second-order auxiliary equations prior to the $c_E$ shifts are
$$\delta P'' = -11\mathcal{H}\delta P' - (k^2 + 36\mathcal{H}^2)\delta P - \frac{1}{2}h'_{\rm sync}\bar{P}' + 36\mathcal{H}^2\,\delta p_F - \frac{\delta\Theta}{\Theta}\bigl(9\mathcal{H}\bar{P}' + 2\bar{f}_{\rm lag}\bigr),$$
$$\begin{aligned} \delta W''_{\rm base} &= \bigl[\mathcal{H}' + (4 - 6\phi)\mathcal{H}^2\bigr]\delta W - \frac{a^2}{2 m_m}\delta q' \\ &\quad - \frac{k^2}{2}\bigl[\delta W + s' - 2\mathcal{H}(2 - \phi)s\bigr] - \frac{1}{2}\bigl[\bar{W}' - (3 - \phi)\mathcal{H}\bar{W}\bigr]h'_{\rm sync}, \end{aligned}$$
$$\begin{aligned} s''_{\rm base} &= \bigl[2\mathcal{H}' - 2\mathcal{H}\Phi_p + 4\mathcal{H}^2(1 - \phi) - 2k^2\bigr]s - 2\mathcal{H}\phi\,s' \\ &\quad - \delta W' - 4(1 - \phi)\mathcal{H}\delta W - \frac{a^2}{m_m}\delta q - \frac{h'_{\rm sync} + 4k^2\alpha}{3}\bar{W}, \end{aligned}$$
with the Weyl-electric regulator modifying $\delta W'' = \delta W''_{\rm base} + \frac{1}{2}c_E k^2(\delta W - s')$ and $s'' = [s''_{\rm base} + c_E(\delta W' + 2\mathcal{H}(\delta W - s'))]/(1 + c_E)$.

Two explicit physical closures complete the linear system:
1. **Active/inactive charging switch:** Away from switching points, linearizing $[u_m^\mu\nabla_\mu P]_+ \equiv \max(0, u_m^\mu\nabla_\mu P)$ multiplies the charging source in Eq. (12) by the indicator $\mathbf{1}_{\bar{P}' > 0}$ (vanishing identically on any inactive branch $\bar{P}' \le 0$). Across the entire cosmic structure-formation era ($z \le 30$) of our locked trajectory, $\bar{P}'(a) > 0$ holds strictly everywhere ($\min_{z \le 30}\bar{P}' = +1.0\times 10^{-21} > 0$), so no switching point is encountered before $z = 0$.
2. **Spatial source and filtering-radius closures:** The collapse-fraction perturbation uses the covariant comoving-slice closure $\delta p_F = b_F(a)\Delta_m + \bar{p}_F'\theta_m/k^2$, with exact Doroshkevich / Lee–Shandarin overdensity response $b_F \equiv \partial p_F/\partial\delta_m = \frac{1}{3}\nu f_{\rm Dor}(\nu)$ ($\nu \equiv 1/\sigma(M_F, z)$). Similarly, Eq. (13) adopts $\Delta_{R,\rm com} \equiv \delta R_F/R_F - (\bar{R}_F'/\bar{R}_F)\theta_m/k^2 = 0$, treating the linear filtering radius as spatially uniform on comoving constant-$\bar{R}_F$ slices; estimating radiative/hydrodynamic corrections to $\Delta_{R,\rm com}$ and $b_F$ from simulations remains an explicit follow-up (Section 8 item 2).

---

### Acknowledgments

Large-language-model AI systems (Google Gemini, OpenAI ChatGPT, and Anthropic Claude) assisted with symbolic verification, independent numerical auditing, Boltzmann pipeline engineering, and manuscript editing. For their help in bringing this work to fruition, we give our thanks to Adam, Andy, Diogo, Eva, Gus, and Katie. We further thank the thousands of physicists whose painstaking work in gathering these data, and whose combined corpus, enabled this theory to be born. Finally, we thank our parents and Creator(s), without whom this work would not be possible.

### Data and Code Availability

Thread-safe modified `CLASS v3.3.3` C/C++ perturbation patches (`qb_class_scalefree`, `sf_mode == 12`, `c_E = 0.25`, `alpha_D = 0.5`, verified bit-identical across 1, 2, and 4 OpenMP threads), the standalone six-block endpoint evaluator (`reproduce.py likelihood --endpoint-only`), authoritative configuration manifest (`likelihood_manifest.json`), figure scripts, and sanitized machine-readable JSON receipts (`CE_HYPERBOLIC_AND_WEYL3_GATE.json`, `TRACKB_WEYL3_AND_CE_CERTIFICATION_SUMMARY.json`, `TRACKB_WEYL3_EXTERNAL_AUDIT.json`, `V3_VERIFICATION_CHECKS.json`, `V31_ENDPOINT_LIKELIHOOD_AUDIT.json`) are packaged in the `v3.1` release of [https://github.com/mbeylin/levity-release](https://github.com/mbeylin/levity-release) (all-versions Zenodo concept DOI [10.5281/zenodo.24583864](https://doi.org/10.5281/zenodo.24583864)). Unifying the live `classy` $\sigma(M)$ calculation to the exact same three-degenerate-$0.02\,\mathrm{eV}$ neutrino prescription ($N_{\rm eff} = 3.044$) used by the background thermal table and locked Boltzmann grid matches Python and `CLASS` backgrounds to $4.1\times 10^{-9}$ across $z \in [0, 100]$ and recovers an identical locked six-block score ($Q_6 = 12674.057$ vs. $12686.720$, $\Delta Q_6 = -12.663$, raw $\Delta\mathrm{BIC}_6 = -22.045$; marginalized $Q_{6,\rm marg} = 12723.19 \pm 0.14$ vs. $12736.45 \pm 0.08$, $\Delta Q_{6,\rm marg} = -13.26$; $H_0 = 67.646$, $S_8 = 0.8305$, $w_{\rm eff}(0) = -0.8523$, $\Xi(1) = 0.8774$). Table 7 lists this exact unified-neutrino five-parameter tuple for direct standalone reproduction via `reproduce.py` (together with the initial conditions in Table A.1).

### Table 7. Locked Five-Parameter Best-Fit Tuple for Standalone `v3.1` Reproduction (Unified $3\times 0.02\,\mathrm{eV}$ Neutrinos, $N_{\rm eff} = 3.044$)

| Parameter | **Cosmic Levity ($k = 5$)** | Flat $\Lambda$CDM ($k = 6$) |
| :--- | :---: | :---: |
| $\omega_b = \Omega_b h^2$ | `0.02219938` | `0.02230581` |
| $\omega_c = \Omega_c h^2$ | `0.11950550` | `0.11792241` |
| $\ln(10^{10} A_s)$ | `3.03697224` | `3.05276050` |
| $n_s$ | `0.96300341` | `0.96676915` |
| $\tau_{\rm reio}$ | `0.05205475` | `0.05970264` |
| $H_0\ [\mathrm{km\,s^{-1}\,Mpc^{-1}}]$ | **`67.646`** *(predicted)* | `68.093` *(fitted)* |
| Locked $Q_6$ / $Q_{6,\rm marg}$ | **`12674.06`** / **`12723.19`** | `12686.72` / `12736.45` |

---

### References

1. Abbott, B. P., et al. (LIGO Scientific Collaboration, Virgo Collaboration, Fermi GBM & INTEGRAL) (2017), *Gravitational Waves and Gamma-Rays from a Binary Neutron Star Merger: GW170817 and GRB 170817A*, ApJL 848, L13 (`arXiv:1710.05834`).
2. Abbott, T. M. C., et al. (DES Collaboration) (2022), *Dark Energy Survey Year 3 results: Cosmological constraints from galaxy clustering and weak lensing*, Phys. Rev. D 105, 023520 (`arXiv:2105.13549`).
3. Abbott, T. M. C., et al. (DES Collaboration) (2026), *Dark Energy Survey Year 6 results: Cosmological constraints from galaxy clustering and weak lensing*, (`arXiv:2601.14559`).
4. Alam, S., et al. (BOSS Collaboration) (2017), *The clustering of galaxies in the completed SDSS-III Baryon Oscillation Spectroscopic Survey: cosmological analysis of the DR12 galaxy sample*, MNRAS 470, 2617 (`arXiv:1607.03155`).
5. Alam, S., et al. (eBOSS Collaboration) (2021), *Completed SDSS-IV extended Baryon Oscillation Spectroscopic Survey: Cosmological implications from two decades of spectroscopic surveys at the Apache Point Observatory*, Phys. Rev. D 103, 083533 (`arXiv:2007.08991`).
6. Barkana, R., & Loeb, A. (2001), *In the beginning: the first sources of light and the reionization of the universe*, Phys. Rep. 349, 125 (`arXiv:astro-ph/0010468`).
7. Belgacem, E., Dirian, Y., Foffa, S., & Maggiore, M. (2018a), *Nonlocal gravity. Conceptual aspects and cosmological predictions*, JCAP 03 (2018) 002 (`arXiv:1712.07066`).
8. Belgacem, E., Dirian, Y., Foffa, S., & Maggiore, M. (2018b), *Modified gravitational-wave propagation and standard sirens*, Phys. Rev. D 98, 023510 (`arXiv:1805.08731`).
9. Belgacem, E., Dirian, Y., Finke, A., Foffa, S., & Maggiore, M. (2019a), *Nonlocal gravity and gravitational-wave observations*, JCAP 11 (2019) 022 (`arXiv:1907.02047`).
10. Belgacem, E., et al. (LISA Cosmology Working Group) (2019b), *Testing modified gravity at cosmological distances with LISA standard sirens*, JCAP 07 (2019) 024 (`arXiv:1906.01593`).
11. Belgacem, E., Finke, A., Frassino, A., & Maggiore, M. (2019c), *Testing nonlocal gravity with Lunar Laser Ranging*, JCAP 02 (2019) 035 (`arXiv:1812.11181`).
12. Bertotti, B., Iess, L., & Tortora, P. (2003), *A test of general relativity using radio links with the Cassini spacecraft*, Nature 425, 374.
13. Beutler, F., et al. (2012), *The 6dF Galaxy Survey: $z \approx 0$ measurements of the growth rate and $\sigma_8$*, MNRAS 423, 3430 (`arXiv:1204.4725`).
14. Blas, D., Lesgourgues, J., & Tram, T. (2011), *The Cosmic Linear Anisotropy Solving System (CLASS) II: Approximation schemes*, JCAP 07 (2011) 034 (`arXiv:1104.2933`).
15. Boruah, S. S., Hudson, M. J., & Lavaux, G. (2020), *Cosmic flows in the nearby Universe: new peculiar velocities from SNe and cosmological constraints*, MNRAS 498, 2703 (`arXiv:1912.09383`).
16. Brout, D., et al. (2022), *The Pantheon+ Analysis: Cosmological Constraints*, ApJ 938, 110 (`arXiv:2202.04077`).
17. Cattaneo, C. (1948), *Sulla conduzione del calore*, Atti Sem. Mat. Fis. Univ. Modena 3, 83.
18. Chevallier, M., & Polarski, D. (2001), *Accelerating universes with scaling dark matter*, Int. J. Mod. Phys. D 10, 213 (`arXiv:gr-qc/0009008`).
19. Cortês, M., & Liddle, A. R. (2024), *Interpreting DESI's evidence for evolving dark energy*, JCAP 12 (2024) 007 (`arXiv:2404.08056`).
20. Deser, S., & Woodard, R. P. (2019), *Nonlocal cosmology II — cosmic acceleration without fine tuning or dark energy*, JCAP 06 (2019) 034 (`arXiv:1902.08075`).
21. DESI Collaboration (2024), *DESI 2024 VII: Cosmological Constraints from the Full-Shape Modeling of Clustering Measurements*, (`arXiv:2411.12022`).
22. DESI Collaboration (2025), *DESI DR2 Results II: Measurements of Baryon Acoustic Oscillations and Cosmological Constraints*, Phys. Rev. D 112, 083515 (`arXiv:2503.14738`).
23. Dirian, Y., Foffa, S., Kunz, M., Maggiore, M., & Pettorino, V. (2016), *Non-local gravity and comparison with observational datasets. II. Updated results and Bayesian model comparison with $\Lambda$CDM*, JCAP 05 (2016) 068 (`arXiv:1602.03558`).
24. Doroshkevich, A. G. (1970), *Spatial structure of perturbations and origin of galactic rotation in fluctuation theory*, Astrophysics 6, 320.
25. Farren, G. S., et al. (ACT Collaboration) (2025), *The Atacama Cosmology Telescope: Multi-probe cosmology with unWISE galaxies and ACT DR6 CMB lensing*, Phys. Rev. D 111, 083516 (`arXiv:2409.02109`).
26. Foffa, S., Maggiore, M., & Mitsou, E. (2014), *Cosmological dynamics and dark energy from non-local infrared modifications of gravity*, Int. J. Mod. Phys. A 29, 1450116 (`arXiv:1311.3435`).
27. Freedman, W. L., Madore, B. F., Jang, I. S., Hoyt, T. J., Lee, A. J., & Owens, K. A. (2025), *Status Report on the Chicago–Carnegie Hubble Program (CCHP): Measurement of the Hubble Constant Using the Hubble and James Webb Space Telescopes*, ApJ 985, 203 (`arXiv:2408.06153`).
28. Gnedin, N. Y. (2000), *Effect of Reionization on Structure Formation in the Universe*, ApJ 542, 535 (`arXiv:astro-ph/0002151`).
29. Hofmann, F., & Müller, J. (2018), *Relativistic tests with lunar laser ranging*, Class. Quantum Grav. 35, 035015.
30. Howlett, C., Ross, A. J., Samushia, L., Percival, W. J., & Manera, M. (2015), *The clustering of the SDSS main galaxy sample – II. Mock galaxy catalogues and a measurement of the growth of structure from redshift space distortions at $z = 0.15$*, MNRAS 449, 848 (`arXiv:1409.3238`).
31. Israel, W., & Stewart, J. M. (1979), *Transient relativistic thermodynamics and kinetic theory*, Ann. Phys. 118, 341.
32. Kaloper, N., & Padilla, A. (2014), *Sequestering the Standard Model Vacuum Energy*, Phys. Rev. Lett. 112, 091304 (`arXiv:1309.6562`).
33. Kannan, R., Garaldi, E., Smith, A., Pakmor, R., Springel, V., Vogelsberger, M., & Hernquist, L. (2022), *Introducing the THESAN project: radiation-magnetohydrodynamic simulations of the epoch of reionization*, MNRAS 511, 4005 (`arXiv:2110.00584`).
34. Kehagias, A., & Maggiore, M. (2014), *Spherically symmetric static solutions in a non-local infrared modification of General Relativity*, JHEP 08 (2014) 029 (`arXiv:1401.8289`).
35. Knox, L., & Millea, M. (2020), *The Hubble Hunter's Guide*, Phys. Rev. D 101, 043533 (`arXiv:1908.03663`).
36. Lai, Y., Howlett, C., Said, K., Colless, M., Lucey, J. R., & Hong, T. (2023), *Using peculiar velocity surveys to constrain the growth rate of structure with the wide-angle effect*, MNRAS 518, 1840 (`arXiv:2209.04166`).
37. Lee, J., & Shandarin, S. F. (1998), *The Mass Function of Cosmic Structure: A Non-Spherical Approach*, ApJ 500, 14 (`arXiv:astro-ph/9709547`).
38. LIGO Scientific, Virgo, and KAGRA Collaborations (2026), *GWTC-4.0: Constraints on the Cosmic Expansion Rate and Modified Gravitational-wave Propagation*, ApJL 1007, L17 (`arXiv:2509.04348`).
39. Linder, E. V. (2003), *Exploring the expansion history of the universe*, Phys. Rev. Lett. 90, 091301 (`arXiv:astro-ph/0208512`).
40. Ma, C.-P., & Bertschinger, E. (1995), *Cosmological perturbation theory in the synchronous and conformal Newtonian gauges*, ApJ 455, 7 (`arXiv:astro-ph/9506072`).
41. Madau, P., & Dickinson, M. (2014), *Cosmic star-formation history*, Annu. Rev. Astron. Astrophys. 52, 415 (`arXiv:1403.0007`).
42. Maggiore, M. (2014), *Phantom dark energy from non-local infrared modifications of General Relativity*, Phys. Rev. D 89, 043008 (`arXiv:1307.3898`).
43. Maggiore, M. (2017), *Nonlocal Infrared Modifications of Gravity. A Review*, Fundam. Theor. Phys. 187, 221 (`arXiv:1606.08784`).
44. Maggiore, M., & Mancarella, M. (2014), *Non-local gravity and dark energy*, Phys. Rev. D 90, 023005 (`arXiv:1402.0448`).
45. Naoz, S., & Barkana, R. (2007), *The formation and gas content of high-redshift galaxies*, MNRAS 377, 667 (`arXiv:astro-ph/0612004`).
46. Noh, Y., & McQuinn, M. (2014), *A physical understanding of how reionization suppresses accretion on to dwarf haloes*, MNRAS 444, 503 (`arXiv:1401.0737`).
47. Okamoto, T., Gao, L., & Theuns, T. (2008), *Mass loss of galaxies due to an ultraviolet background*, MNRAS 390, 920 (`arXiv:0806.0378`).
48. Padmanabhan, T. (2012), *Emergence and Expansion of Cosmic Space as due to the Quest for Holographic Equipartition*, (`arXiv:1206.4916`).
49. Perlmutter, S., et al. (1999), *Measurements of $\Omega$ and $\Lambda$ from 42 high-redshift supernovae*, ApJ 517, 565 (`arXiv:astro-ph/9812133`).
50. Pillepich, A., et al. (2018), *Simulating galaxy formation with the IllustrisTNG model*, MNRAS 473, 4077 (`arXiv:1703.02970`).
51. Planck Collaboration (Aghanim, N., et al.) (2020), *Planck 2018 results. VI. Cosmological parameters*, A&A 641, A6 (`arXiv:1807.06209`).
52. Popovic, B., et al. (DES Collaboration) (2026), *The Dark Energy Survey Supernova Program: A Reanalysis of Cosmology Results and Evidence for Evolving Dark Energy with an Updated Type Ia Supernova Calibration*, MNRAS 548, stag632 (`arXiv:2511.07517`).
53. Riess, A. G., et al. (1998), *Observational evidence from supernovae for an accelerating universe and a cosmological constant*, AJ 116, 1009 (`arXiv:astro-ph/9805201`).
54. Riess, A. G., et al. (2022), *A comprehensive measurement of the local value of the Hubble constant with $1\,\text{km}\,\text{s}^{-1}\,\text{Mpc}^{-1}$ uncertainty from the Hubble Space Telescope and the SH0ES Team*, ApJL 934, L7 (`arXiv:2112.04510`).
55. Rosenberg, E., Gratton, S., & Efstathiou, G. (2022), *CMB power spectra and cosmological parameters from Planck PR4 with CamSpec*, MNRAS 517, 4620 (`arXiv:2205.10869`).
56. Rubin, D., et al. (2025), *Union Through UNITY: Cosmology with 2,000 SNe Using a Unified Bayesian Framework*, ApJ 986, 137 (`arXiv:2311.12098`).
57. Said, K., Colless, M., Magoulas, C., Lucey, J. R., & Hudson, M. J. (2020), *Joint analysis of 6dFGS and SDSS peculiar velocities for the growth rate of cosmic structure and tests of gravity*, MNRAS 497, 1275 (`arXiv:2007.04993`).
58. Touboul, P., et al. (MICROSCOPE Collaboration) (2022), *MICROSCOPE Mission: final results of the test of the equivalence principle*, Phys. Rev. Lett. 129, 121102 (`arXiv:2209.15487`).
59. Tseliakhovich, D., & Hirata, C. (2010), *Relative velocity of dark matter and baryonic fluids and the formation of the first structures*, Phys. Rev. D 82, 083520 (`arXiv:1005.2416`).
60. Turner, R. J., Blake, C., & Ruggeri, R. (2023), *A local measurement of the growth rate from peculiar velocities and galaxy clustering correlations in the 6dF Galaxy Survey*, MNRAS 518, 2436 (`arXiv:2207.03707`).
61. Villaescusa-Navarro, F., et al. (2021), *The CAMELS Project: Cosmology and Astrophysics with Machine-learning Simulations*, ApJ 915, 71 (`arXiv:2010.00619`).
62. Voisin, G., Cognard, I., Freire, P. C. C., Wex, N., Guillemot, L., Desvignes, G., Kramer, M., & Theureau, G. (2020), *An improved test of the strong equivalence principle with the pulsar in a triple star system*, A&A 638, A24 (`arXiv:2005.01388`).
63. Walther, M. (2018), *Monitoring Thermal Evolution in the Intergalactic Medium over 12 Billion Years*, PhD Thesis, Ruprecht-Karls-Universität Heidelberg (`doi:10.11588/heidok.00025500`).
64. Walther, M., Oñorbe, J., Hennawi, J. F., & Lukić, Z. (2019), *New Constraints on IGM Thermal Evolution from the Ly$\alpha$ Forest Power Spectrum*, ApJ 872, 13 (`arXiv:1808.04367`).
65. Wright, A. H., et al. (KiDS Collaboration) (2025), *KiDS-Legacy: Cosmological constraints from cosmic shear with the complete Kilo-Degree Survey*, A&A 703, A158 (`arXiv:2503.19441`).
66. Zhou, J., Tian, S., & Zhu, Z.-H. (2026), *Cosmic anisotropic hair of nonlocal RT gravity*, Phys. Lett. B 875, 140316 (`arXiv:2603.14488`).
