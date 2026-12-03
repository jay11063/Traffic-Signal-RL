# 600-second disruption test at K = 7 (scenario seeds 3000-3019)

#### Normal

| Controller | Agent seed | Mean wait (s) | P95 wait (s) | Max N | Max S | Max E | Max W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FixedTime (45, 10) | — | 13.81 | 47.27 | 21.60 | 24.70 | 15.00 | 15.70 |
| RuleBased (5) | — | 12.70 | 31.86 | 23.65 | 27.10 | 11.45 | 12.05 |
| Current Q-learning | 0 | 14.05 | 42.29 | 23.85 | 30.30 | 14.30 | 15.30 |
| Current Q-learning | 1 | 13.54 | 44.17 | 23.15 | 29.85 | 15.20 | 15.55 |
| Current Q-learning | 2 | 13.06 | 40.57 | 23.75 | 28.65 | 15.40 | 14.75 |
| **Current Q-learning** | **Mean ± SD** | 13.55 ± 0.50 | 42.34 ± 1.80 | 23.58 ± 0.38 | 29.60 ± 0.85 | 14.97 ± 0.59 | 15.20 ± 0.41 |
| History Q-learning | 0 | 16.01 | 44.40 | 28.90 | 35.10 | 13.55 | 15.25 |
| History Q-learning | 1 | 15.60 | 43.71 | 28.70 | 34.85 | 14.15 | 13.70 |
| History Q-learning | 2 | 14.66 | 43.49 | 24.75 | 33.15 | 14.95 | 15.40 |
| **History Q-learning** | **Mean ± SD** | 15.42 ± 0.69 | 43.87 ± 0.47 | 27.45 ± 2.34 | 34.37 ± 1.06 | 14.22 ± 0.70 | 14.78 ± 0.94 |

#### Disrupted

| Controller | Agent seed | Mean wait (s) | P95 wait (s) | Max N | Max S | Max E | Max W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FixedTime (45, 10) | — | 37.49 | 185.12 | 36.75 | 59.75 | 25.85 | 26.60 |
| RuleBased (5) | — | 33.84 | 126.13 | 41.10 | 65.20 | 19.30 | 20.75 |
| Current Q-learning | 0 | 37.52 | 133.99 | 47.10 | 76.65 | 14.30 | 21.55 |
| Current Q-learning | 1 | 34.12 | 129.01 | 43.75 | 68.55 | 19.50 | 21.95 |
| Current Q-learning | 2 | 34.61 | 141.31 | 42.70 | 65.55 | 18.50 | 24.65 |
| **Current Q-learning** | **Mean ± SD** | 35.41 ± 1.84 | 134.77 ± 6.19 | 44.52 ± 2.30 | 70.25 ± 5.74 | 17.43 ± 2.76 | 22.72 ± 1.69 |
| History Q-learning | 0 | 45.10 | 154.14 | 59.85 | 87.20 | 16.70 | 22.60 |
| History Q-learning | 1 | 52.98 | 174.74 | 75.00 | 102.40 | 13.35 | 15.00 |
| History Q-learning | 2 | 39.82 | 142.67 | 51.35 | 78.80 | 21.00 | 18.00 |
| **History Q-learning** | **Mean ± SD** | 45.97 ± 6.62 | 157.19 ± 16.25 | 62.07 ± 11.98 | 89.47 ± 11.96 | 17.02 ± 3.83 | 18.53 ± 3.83 |

Waiting statistics cover completed vehicles. Across 320 runs, 0 runs had unfinished vehicles (0 vehicles remaining in total).
