# Independent six-block differential

For each final locked physical optimum, evaluate the profiled six-block objective in unmodified CAMB 1.6.5. The two rows are flat ΛCDM and the tabulated Levity effective fluid in PPF with rest-frame sound speed one. Both share CAMB accuracy, three degenerate 0.02 eV neutrinos, effective species count 3.044, Halofit with its Takahashi prescription, and the same official likelihood stack. Each row uses its own fitted expansion rate, primordial coordinates and corresponding native BBN helium fraction. The modified CLASS rows use the same two fixed physical points. No additional fit or nuisance SMC enters the comparison.

For each likelihood block and for their sum, report

$$
D_i=(Q_{i,\mathrm{fluid}}^{\mathrm{CAMB}}-Q_{i,\Lambda}^{\mathrm{CAMB}})
    -(Q_{i,\mathrm{Levity}}^{\mathrm{CLASS}}-Q_{i,\Lambda}^{\mathrm{CLASS}}).
$$

A common additive solver offset cancels. Model-dependent changes in recombination, nonlinear power, numerical integration or the physical perturbation closure can survive. The per-block values and the two absolute solver shifts are needed to interpret a small or large joint difference. For this check, 0.3 Q is the operational meaning of agreement to a few tenths. A successful fluid replay would establish reproducibility of this statistic at these coordinates. It would leave the microscopic source interpretation open.

The seed-background comparison used all 65,536 finite samples of the equation of state. At the single boundary where pressure and density both vanish, their ratio is undefined. CAMB extrapolates from its first finite sample. Sampled expansion rates differed from the native trajectory by at most 1.05 parts per million. The final differential requires both locked scores. Its destination is `gates/fluid_check.json`.
