| Width | Arm | n | Test loss mean ± std (nats/char) | Train s / run | Diverged |
|---|---|---|---|---|---|
| 64 | fp | 10 | 1.7215 ± 0.0124 | 17 | 0 |
| 64 | tern | 10 | 1.8980 ± 0.0146 | 22 | 0 |
| 64 | rot | 10 | 1.8966 ± 0.0114 | 27 | 0 |
| 128 | fp | 10 | 1.6246 ± 0.0081 | 16 | 0 |
| 128 | tern | 10 | 1.7171 ± 0.0073 | 22 | 0 |
| 128 | rot | 10 | 1.7212 ± 0.0084 | 27 | 0 |

Penalty and reduction (nats/char; relative reduction with 95% bootstrap CI)

| Width | P_tern (95% CI) | P_rot (95% CI) | reduction 1 - P_rot/P_tern (95% CI) | L = P_rot - 0.75 P_tern (95% CI) | p (one-sided) | p (Holm) | result |
|---|---|---|---|---|---|---|---|
| 64 | +0.1765 [+0.1638, +0.1893] | +0.1752 [+0.1640, +0.1864] | +0.8% [-5.5%, +6.7%] | +0.0428 [+0.0321, +0.0534] | 1 | 1 | not shown |
| 128 | +0.0924 [+0.0852, +0.0997] | +0.0966 [+0.0888, +0.1043] | -4.5% [-11.9%, +2.7%] | +0.0273 [+0.0204, +0.0341] | 1 | 1 | not shown |

H1 (reduction of the ternary penalty by at least 25% at d = 64 and d = 128): **not supported**

Exploratory (uncorrected): direct difference rotated - plain ternary and rotated - full precision

| Width | rot - tern (nats/char) | 95% CI | Cohen's d | p (two-sided) | rot - fp | 95% CI |
|---|---|---|---|---|---|---|
| 64 | -0.0014 | [-0.0137, +0.0110] | -0.11 | 0.8166 | +0.1752 | [+0.1640, +0.1864] |
| 128 | +0.0042 | [-0.0033, +0.0116] | +0.53 | 0.2548 | +0.0966 | [+0.0888, +0.1043] |
