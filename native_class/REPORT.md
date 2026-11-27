# Cosmic Levity v6 publication closeout

Snapshot 2026-11-25T17:49:28.454291+00:00. Locked six-block certifications received for 6 of 9 models. The publication gate is closed.

## Joint comparison

| Model | Profile ΔQ₆ | Marginal ΔQ₆ | Profile ΔAIC | Profile ΔBIC |
|---|---:|---:|---:|---:|
| LCDM | pending | pending | pending | pending |
| CPL | pending | pending | pending | pending |
| Mirage | pending | pending | pending | pending |
| Thawing | pending | pending | pending | pending |
| LCDM_freeMnu | pending | pending | pending | pending |
| Levity_Clock_a2 | pending | pending | pending | pending |
| Minimal_RT | pending | pending | pending | pending |
| Levity_QB_Live | pending | pending | pending | pending |
| Levity_QB_Monotone | pending | pending | pending | pending |

## Execution

| Independent start | Scored points |
|---|---:|
| CPL_Q6_first | 123 |
| CPL_Q6_first_polish1 | 71 |
| CPL_Q6_second | 199 |
| CPL_Q6_second_polish1 | 58 |
| LCDM_Q6_first | 58 |
| LCDM_Q6_first_polish1 | 82 |
| LCDM_Q6_first_polish2 | 86 |
| LCDM_Q6_second | 126 |
| LCDM_Q6_second_polish1 | 92 |
| LCDM_Q6_second_polish2 | 90 |
| LCDM_freeMnu_Q6_first | 127 |
| LCDM_freeMnu_Q6_first_polish1 | 52 |
| LCDM_freeMnu_Q6_second | 155 |
| LCDM_freeMnu_Q6_second_polish1 | 49 |
| LCDM_noSN_first | 45 |
| LCDM_noSN_second | 122 |
| Levity_Clock_a2_Q6_first | 57 |
| Levity_Clock_a2_Q6_first_polish1 | 98 |
| Levity_Clock_a2_Q6_first_polish2 | 104 |
| Levity_Clock_a2_Q6_second | 130 |
| Levity_Clock_a2_Q6_second_polish1 | 200 |
| Levity_Clock_a2_Q6_second_polish2 | 162 |
| Levity_QB_Live_Q6_first | 71 |
| Levity_QB_Live_Q6_first_polish1 | 98 |
| Levity_QB_Live_Q6_second | 113 |
| Levity_QB_Live_Q6_second_polish1 | 50 |
| Levity_QB_Live_noSN_first | 139 |
| Levity_QB_Live_noSN_first_polish1 | 108 |
| Levity_QB_Live_noSN_first_polish2 | 102 |
| Levity_QB_Live_noSN_second | 140 |
| Levity_QB_Live_noSN_second_polish1 | 98 |
| Levity_QB_Live_noSN_second_polish2 | 100 |
| Levity_QB_Monotone_Q6_first | 503 |
| Levity_QB_Monotone_Q6_first_polish1 | 102 |
| Levity_QB_Monotone_Q6_first_polish2 | 170 |
| Levity_QB_Monotone_Q6_second | 361 |
| Levity_QB_Monotone_Q6_second_polish1 | 130 |
| Levity_QB_Monotone_Q6_second_polish2 | 102 |
| Minimal_RT_Q6_first | 114 |
| Minimal_RT_Q6_second | 81 |
| Mirage_Q6_first | 120 |
| Mirage_Q6_second | 167 |
| Thawing_Q6_first | 98 |
| Thawing_Q6_second | 125 |

## Physical checks

The initial gauge check covered 9,144 transformed states. The largest normalized residual was 3.17e-16.

The hamiltonian trace check reached 4.461e-10 against the absolute 1e−10 threshold. The largest energy and expanded momentum-divergence residuals were 7.43e-12 and 4.13e-16.

The fitted modes trace check reached 1.369e-10 against the absolute 1e−10 threshold. The largest energy and expanded momentum-divergence residuals were 3.17e-12 and 4.15e-16.

At the regression coordinates, minimal RT gives m/H₀ = 0.677746, w(0) = -1.041501 and Ξ∞ = 0.935285. Integrating the future background gives a critical scale factor of 7.6592. These use the seed cosmology.

With stable 192-node neutrino quadrature the unchanged production perturbation equations give a maximum |C₀₀|/N of 1.365e-10. The matched 64-node source-off comparison bounds the excess at 2.21e-11. These answer different numerical questions.

The pressure-work diagnostic gave 2.44e-11. The campaign keeps inherited CLASS baryon continuity in every fitted arm and records the absolute gate as missed.

At the handoff reference cosmology (h = 0.6754, Ωₘ = 0.313), the native minimal-RT calculation gives m/H₀ = 0.675360, w₀ = -1.041610, Ξ∞ = 0.936298 and a critical scale factor of 7.719546.

The matched CAMB PPF six-block comparison is waiting for both locked optima. Its fixed-input background check agreed to 1.05 parts per million. [Differential definition and units](CAMB_COMPARISON.md)

At the seed cosmology the native CLASS tensor kernel brackets its friction crossing between a = 7.657729 and 7.659493. The independent future integration agrees to 6.4e-11 in a.

The B9 data files are present. The matching DES Y3 and KiDS-Legacy shear likelihood pipelines were unavailable in the specified cache.

The native likelihood conventions, absolute per-block scores, constraint diagnostics and Gaussian intervals are in the accompanying Markdown and JSON files. A pending entry means its required receipt has yet to be written.
