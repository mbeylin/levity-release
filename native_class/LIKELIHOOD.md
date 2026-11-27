# Cosmic Levity v6 likelihood

The primary statistic is the sum of the profiled PR4 CamSpec TTTEEE likelihood, lowTT, SimAll lowEE, DESI DR2 BAO, DES-Dovekie supernovae and unWISE × ACT/Planck. Their vector sizes are 9,915, 28, 28, 13, 1,820 and 71. The six-block count for BIC is 11,875. The fit excludes SDSS LRG and eBOSS QSO. Removing those overlapping catalogues addresses a specific double count. The product likelihood retains the supplied treatment of shared sky and CMB calibration.

Each sky profiles the nine official CamSpec nuisance parameters from two starts. The three calibration priors have means of one and widths 0.0025, 0.01 and 0.01. Foreground amplitudes and tilts use their official support. The common calibration prior enters the CamSpec block once. The restart agreement threshold is 0.0001 Q and direct official CamSpec replay tolerance is 0.000002 Q. The unWISE joint block includes the lensing-likelihood correction, lensing auto spectrum and CLEFT. Its nuisance evaluation uses profiling during optimization. Four independent SMC replicas supply the marginalized score and its uncertainty at each final locked optimum. The SN intercept is profiled with the full STAT+SYS precision matrix. The quoted SN score excludes its model-independent additive normalization.

Space is flat. CLASS uses synchronous gauge, HyRec, BBN-consistent helium, Halofit and a CMB temperature of 2.7255 K. The fixed mass is 0.06 eV in three degenerate states, represented by one distribution with degeneracy three. Their temperature ratio is 0.7163687246184776 for effective relativistic count 3.044. The free-mass arm allows zero, at which the three states are represented by massless radiation. Each candidate shares the angular coarse grid and locked P_RT* precision. The restart gate is applied to independently optimized coarse objectives. Both locked likelihood conventions are evaluated at the selected profiled optimum.

Hard search bounds are wb [0.014, 0.035], wc [0.06, 0.22], ln(10¹⁰ As) [2.4, 3.7], ns [0.85, 1.12], tau [0.01, 0.18], H0 [45, 95] km/s/Mpc, m²/H100² [0.01, 50], U_sat [1e−8, 0.16], w0 [−2.5, −0.2], wa [−3.5, 2.5], and summed neutrino mass [0, 3] eV. Fluid histories require w0 + wa < 0. U_sat uses a logarithmic search coordinate. Modified-gravity models infer H0 from the retarded flat solution at the selected mass. Cosmological parameter counts are 6 for ΛCDM and minimal RT, 8 for CPL, and 7 for the remaining families. Shared nuisance parameters cancel in relative information criteria.

The baryonic source uses a survey-clock stellar luminosity history convolved with the supplied analytic population kernel. The AGN term has its own bolometric luminosity function integrated over 10⁴²–10⁴⁸ erg/s. Its proper-time-integrated emissivity is 0.08 times the stellar energy on the survey cosmology. The fitted source uses the live expansion rate in the denominator at every integration step. The luminosity function beyond redshift seven is an extrapolation. See [Shen et al., Global Fit B](https://arxiv.org/abs/2001.02696).

The baryon-comoving emissivity bias is transformed into synchronous gauge with its clock term. The geometric-density perturbation uses the total density on the same baryon-comoving slicing. The primary bias is 1.5. This prescribes a phenomenological emissivity response whose cosmological predictions are tested here.

The primary analysis retains the inherited CLASS baryon continuity equation. The optional pressure-work term appears only in a separate diagnostic executable. The initial 192-node check misses the absolute Hamiltonian gate, which remains a publication limitation.

B5 evaluates both benchmark cosmologies in unmodified CAMB with three degenerate neutrinos summing to 0.06 eV, effective species count 3.044, Takahashi Halofit matter power, matching primordial parameters and a tabulated PPF fluid with rest-frame sound speed one. Subtracting the CAMB ΛCDM score from the CAMB fluid score gives a differential comparison with the analogous CLASS statistic. Both absolute scores and the six contributions to the double difference are retained. The full table contains the physical pressure and density at the initial zero-stress boundary where their ratio is undefined.

## Physical source and numerical checks

Let $N=\ln a$ and let $j$ be radiated rest-mass equivalent per unit proper time and comoving volume. The stellar emissivity is

$$
 j_\star(t)=0.002\int^t\!dt'\,\psi(t')\,
 \frac{0.3}{3\,\mathrm{Myr}}\left(1+\frac{t-t'}{3\,\mathrm{Myr}}\right)^{-1.3}.
$$

The age kernel integrates to one on the positive real line. It is a fixed population-level approximation, and its normalization sets the units of the inferred $U_{\rm sat}$. The SFR density uses the MD14 form with the specified high-redshift increment. Stellar ages and the luminosity-function normalization use the survey reference clock with $h=0.7$ and $\Omega_m=0.3$. A single multiplier on the independently shaped Shen luminosity density enforces $\int j_{\rm AGN}\,dt=0.08\int j_\star\,dt$. The factor of 0.08 is relative to stars.

On each trial cosmology, the dimensionless source is $w=(j_\star+j_{\rm AGN})/(\rho_{b0}H)$ with live $H$ in inverse years. In conformal units with $c=1$,

$$
 U_B''+2\mathcal H U_B'=3\omega_b H_{100}^2 w/a.
$$

The primary response is $\chi=x/(1+x)^2$ with $x=U_B/U_{\rm sat}$, the monotone control uses $x/(1+x)$, and the minimal-RT comparator uses the curvature trace and $\chi=U$. In the baryon-comoving frame the fractional Law B fluctuation is $b_Q\Delta_b-\tfrac{1}{2}\Delta_{\rm tot}^{(b)}$. The synchronous implementation restores the source-clock term $\bar J'_B\theta_b/(k^2\bar J_B)$. Density and velocity conventions, table units and the individual stress terms are recorded in the local numerical kernel. The raw source starts at redshift 10,000. The pedestal check changes only the initial auxiliary-field value by $7.2\times10^{-4}U_{\rm sat}$.

The absolute Hamiltonian check evolves the scalar metric trace independently of its Hamiltonian constraint. The logged 0i equation is an algebraic check on the recorded metric derivative. The stress-divergence check separately uses the evolved auxiliary fields and their time derivatives. The publication threshold for the absolute Hamiltonian residual is $10^{-10}$ over $0\le z\le 1000$. The converged neutrino momentum integration uses Gauss–Legendre nodes on $0\le q/T_\nu\le 60$. A comparison between 128 and 192 nodes and the distinct baryon pressure-work branch are available in the regression receipt.

The Hessian uses the center and four signed corners for every coordinate pair. The mixed curvature follows from the alternating sum. The mean of each quartet minus its center gives the sum of the two diagonal Fisher coefficients to second order in the symmetric step. Solving all pair sums provides the diagonal coefficients and an overdetermination residual. This gives 85 and 61 points for the seven- and six-coordinate models. Gaussian draws use this measured local covariance when it is positive definite. The $S_8$ intervals use the native second-order response with the first-order result and holdout errors recorded. Drag horizons are computed from native thermodynamics at each draw.
