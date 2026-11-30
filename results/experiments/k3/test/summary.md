# Held-out test at K = 3 (scenario seeds 3000–3019)

#### Normal

| Controller | Agent seed | Mean wait (s) | P95 wait (s) | Max N | Max S | Max E | Max W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FixedTime (45, 10) | — | 13.81 | 47.27 | 21.60 | 24.70 | 15.00 | 15.70 |
| RuleBased (5) | — | 11.86 | 32.77 | 22.85 | 25.35 | 13.90 | 14.65 |
| Current Q-learning | 0 | 30.28 | 79.60 | 47.80 | 56.90 | 15.55 | 15.75 |
| Current Q-learning | 1 | 29.68 | 78.56 | 46.55 | 56.70 | 14.80 | 14.65 |
| Current Q-learning | 2 | 14.82 | 54.88 | 23.30 | 25.70 | 17.15 | 16.75 |
| **Current Q-learning** | **Mean ± SD** | 24.93 ± 8.76 | 71.01 ± 13.98 | 39.22 ± 13.80 | 46.43 ± 17.96 | 15.83 ± 1.20 | 15.72 ± 1.05 |
| History Q-learning | 0 | 113.71 | 297.84 | 147.00 | 157.90 | 11.95 | 12.10 |
| History Q-learning | 1 | 165.41 | 426.71 | 193.75 | 205.35 | 11.15 | 12.65 |
| History Q-learning | 2 | 18.72 | 49.26 | 34.25 | 40.05 | 13.90 | 14.00 |
| **History Q-learning** | **Mean ± SD** | 99.28 ± 74.40 | 257.94 ± 191.86 | 125.00 ± 81.99 | 134.43 ± 85.11 | 12.33 ± 1.41 | 12.92 ± 0.98 |

#### Disrupted

| Controller | Agent seed | Mean wait (s) | P95 wait (s) | Max N | Max S | Max E | Max W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FixedTime (45, 10) | — | 22.75 | 90.17 | 31.15 | 37.15 | 19.80 | 20.75 |
| RuleBased (5) | — | 20.08 | 65.45 | 38.95 | 45.95 | 14.65 | 15.45 |
| Current Q-learning | 0 | 45.97 | 132.89 | 65.20 | 79.90 | 15.25 | 17.15 |
| Current Q-learning | 1 | 44.34 | 127.34 | 65.70 | 77.30 | 16.40 | 14.95 |
| Current Q-learning | 2 | 22.41 | 80.21 | 33.85 | 37.75 | 20.40 | 22.20 |
| **Current Q-learning** | **Mean ± SD** | 37.58 ± 13.16 | 113.48 ± 28.95 | 54.92 ± 18.25 | 64.98 ± 23.62 | 17.35 ± 2.70 | 18.10 ± 3.72 |
| History Q-learning | 0 | 121.62 | 326.06 | 154.10 | 167.35 | 12.20 | 12.00 |
| History Q-learning | 1 | 170.89 | 450.42 | 196.95 | 209.75 | 11.90 | 12.70 |
| History Q-learning | 2 | 32.21 | 98.35 | 51.20 | 62.15 | 15.05 | 16.00 |
| **History Q-learning** | **Mean ± SD** | 108.24 ± 70.30 | 291.61 ± 178.55 | 134.08 ± 74.91 | 146.42 ± 75.99 | 13.05 ± 1.74 | 13.57 ± 2.14 |

Waiting statistics cover completed vehicles. Across 320 runs, 0 runs had unfinished vehicles (0 vehicles remaining in total).
