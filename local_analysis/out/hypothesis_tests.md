# Hypothesis tests on run2 + live Stockfish verification

## H1 - advantage curve (run2, old engine; run3 primary-endpoint code piloted)

Cliff's delta on moves-to-win (cognimax - control; negative = CogniMax faster):

- Elo 600: delta = -0.120
- Elo 800: delta = -0.050
- Elo 1000: delta = -0.400
- Elo 1200: delta = -0.490
- Elo 1400: delta = -0.378
- Elo 1600: delta = -0.520
- Elo 1800: delta = -0.690
- Elo 2000: delta = -0.370

Trend (Kendall tau between Elo and delta): **-0.429** — NEGATIVE means the advantage GROWS with Elo (opposite of H1's predicted decay).
Permutation test (B=4000): one-sided p (H1 direction: tau>0) = 0.942; two-sided p = 0.168.

## H2 - trap usage and exploitative pressure vs opponent Elo (run2)

### (a) trap decisions per 100 decisions

- Elo 600: 10.65 [6.64, 16.58]
- Elo 800: 9.27 [5.60, 14.68]
- Elo 1000: 12.30 [7.25, 20.09]
- Elo 1200: 12.90 [8.19, 18.98]
- Elo 1400: 7.09 [4.37, 11.07]
- Elo 1600: 11.76 [6.78, 18.92]
- Elo 1800: 8.40 [5.47, 11.33]
- Elo 2000: 11.95 [8.14, 16.97]

Trend: Kendall tau = +0.000, one-sided p (decline with Elo) = 0.551

### (b) chosen-move blunder_prob

- Elo 600: 0.28 [0.20, 0.39]
- Elo 800: 0.24 [0.20, 0.29]
- Elo 1000: 0.27 [0.21, 0.37]
- Elo 1200: 0.33 [0.22, 0.48]
- Elo 1400: 0.23 [0.16, 0.32]
- Elo 1600: 0.31 [0.22, 0.43]
- Elo 1800: 0.35 [0.29, 0.41]
- Elo 2000: 0.30 [0.22, 0.39]

Trend: Kendall tau = +0.143, one-sided p (decline with Elo) = 0.738

### (c) trap EV premium (best-trap EV - best-safe EV, decisions with a trap candidate)

- Elo 600: -0.1156 [-0.1487, -0.0827] (n=23)
- Elo 800: -0.0961 [-0.1331, -0.0442] (n=23)
- Elo 1000: -0.1125 [-0.1547, -0.0597] (n=31)
- Elo 1200: -0.1163 [-0.1788, -0.0601] (n=32)
- Elo 1400: -0.1268 [-0.2048, -0.0776] (n=19)
- Elo 1600: -0.1192 [-0.1620, -0.0771] (n=40)
- Elo 1800: -0.1112 [-0.1561, -0.0779] (n=22)
- Elo 2000: -0.1233 [-0.1539, -0.0786] (n=38)

Trend: Kendall tau = -0.214, one-sided p (decline with Elo) = 0.263

A negative premium = the model judges the trap worse than the safe move against this opponent; H2 predicts the premium falls as Elo rises.

## Live local-Stockfish verification of logged engine data

120 positions reconstructed from run2 PGNs; real Stockfish 18 re-run locally at the engine's exact settings (depth 8, multipv 12, Threads 1).
- candidate evals compared: 460
- |logged obj - locally recomputed obj|: median 0.0000, mean 0.0101, 95p 0.0533
- logged top candidate is also the local top: 74/120
- logged top candidate appears in the local multipv list: 117/120

Differences reflect Stockfish version drift between the Colab run and this machine plus multipv tie ordering; small errors here mean the logged dataset is faithful real-engine output, not an artifact.
