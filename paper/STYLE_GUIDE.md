# Cosmic Levity Manuscript Style & Writing Guide

This checklist is mandatory for every revision of `cosmic_levity_paper.md`. Run through every rule before compiling the PDF or sharing a draft. The goal is **not** to "look like a professional physics paper" through density, jargon, or number-stuffing—it is to be a clear, honest, self-contained physics paper that convinces working physicists by making every physical idea, derivation, assumption, and test easy to follow.

---

## 1. Abstract Discipline (Strict)
- **Length:** Target **140–210 words** (never exceed 230 words). One crisp paragraph (or two short ones).
- **No number salad or nested parentheticals:** Report only the **4–6 load-bearing numbers** that define the claim (e.g., parameter count $k = 6$ with $\Lambda_{\rm eff} = 0$, $\hat{\kappa} \simeq 0.76$, headline fit improvement $\Delta\chi^2 = -12.46$ and Bayesian evidence $\Delta\ln Z = +5.5$, the nested $\hat{\Omega}_\Lambda \approx 0$ measurement, and the falsifiable standard-siren deficit $\Xi(1) = 0.886$). Leave breakdowns across Pantheon+, Union3, `Q8`, prior variants, `IS_ESS`, and sub-variants to the main text and tables.
- **Zero unexplained acronyms or internal code jargon:** Do **not** put internal pipeline terms (`sf_mode`, `Q6`, `Q8`, `SMC`, `IID IS`, `SNIS`, `MAP`, `BIC`, `arXiv:...`, `PPF`) in the abstract. Use plain physical English ("Bayesian evidence", "six-parameter flat $\Lambda$CDM", "gravitational-wave luminosity distance").
- **Arc:** (1) Physical mechanism in one clear sentence; (2) Core mathematical structure and parameter count; (3) Main empirical result against Planck/DESI/supernovae (including the direct test of $\Lambda_{\rm eff} = 0$); (4) Local-gravity safety and the single decisive falsifiable prediction (LISA / Einstein Telescope standard sirens).

## 2. Sequential, First-Principles Exposition
- **Introduce before using:** Every concept, symbol, dataset, and statistical metric must be defined in plain language *before* it is used in an equation or result table. Never drop a symbol like $\Delta Q_6$, $Q_8$, $c_E$, $\alpha_D$, $\Xi(1)$, $R_{\rm ta}$, or $c_\omega$ before explaining what physical quantity it represents.
- **No skipped derivation steps or hand-waving:** Show every key algebraic step explicitly in the text or appendices (e.g., the cycloid collapse-action integral, exact Weyl-charge conservation $\int G\,d\tau_{\rm ff} = 1$, Palatini uniqueness, Helmholtz asymmetry, tensor friction cancellation, static PPN solution). Never wave away a core step with a bare citation to another paper.
- **Plain-language motivation before equations:** Start each section and major equation block with one or two plain sentences stating *what physical question we are answering* and *why the math takes this form*, then write the equation, then state its physical meaning in words.

## 3. Prose Clarity & Anti-Jargon Rules
- **Eliminate nested parentheticals and number-stuffed sentences:** If a sentence contains more than two numbers or more than one parenthetical clause, split it into two sentences or move the detailed values into the accompanying table.
- **No internal engineering labels in prose:** Refer to code files, JSON receipt names (`V40_K6_...json`), and internal flags (`sf_mode == 14`, `N13`, `N7`, `fast CLASS`) *only* in Data/Code Availability and Appendix A—never inside physics prose or section titles.
- **Spell out acronyms on first use** and avoid introducing acronyms that are used fewer than three times (e.g., write "importance sampling" instead of `IID SNIS`, "sequential Monte Carlo" once instead of `SMC` repeatedly, "baryon acoustic oscillations" before `BAO`, "cosmological constant" instead of `CC`).
- **Keep Conclusions crisp:** Summarize *what was established*, *where the model is candidly limited or tentative*, and *what upcoming measurements will confirm or falsify it*—do not copy-paste the abstract or dump every audit number a third time.

## 4. Intellectual Honesty & Transparency (Peer-Review Standard)
- **Explicitly separate postulates, derivations, and astrophysical inputs:** Never present a macroscopic postulate (e.g., Komar active-mass scaling, $\Lambda_{\rm eff} = 0$) as if it were derived from quantum gravity.
- **No smuggled assumptions or cherry-picked conventions:** Report full multi-parameter refits alongside 1D slices, report where data *do not* discriminate (e.g., $\beta = 1$ vs. $\beta = 2$; raw MCMC $\hat{R}$ vs. zero-autocorrelation importance sampling; retroactive look-elsewhere $p$-values at $2.5\text{--}2.8\sigma$; why $H_0 \simeq 67.2$ does not solve SH0ES).
- **Consistent notation & exact numbers:** Every number in prose, tables, figures, `README.md`, and `reproduce.py` must agree to its printed precision and trace to a verified receipt.

## 5. Pre-Release Verification Gate
Before compiling or publishing any update:
1. Check abstract word count (`<= 220` words) and confirm zero internal jargon/acronyms.
2. Scan prose for any internal filenames, receipt names, or nested multi-number parentheticals; move dense comparisons into tables.
3. Verify every symbol and acronym is defined on first use in sequential reading order.
4. Compile via `node paper/build_revtex_pdf.mjs` and confirm **0 Overfull `\hbox`, 0 Undefined references, 0 Errors**.
5. Run `python reproduce.py receipts` and confirm **100% PASS**.
