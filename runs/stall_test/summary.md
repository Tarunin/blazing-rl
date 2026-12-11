# Stall test: normal policy vs no-stall override

300 held-out stages per seed, the same stages in every condition. Mean over seeds, ± is the 95% CI across seeds. 'change' is the paired per-seed difference from normal. 'no-stall 1-2' forces the kill on maps 1-2, 'no-stall all' also on the boss map's opening wave.

## PPO (jitter), jitter (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 99.7% ± 0.5 | 81.1% ± 6.3 | -18.7% ± 6.7 | 15.9% ± 12.1 | -83.9% ± 11.7 |
| clear rate given boss reached | 99.8% ± 0.6 | 90.8% ± 5.3 | -9.0% ± 5.4 | 17.9% ± 13.7 | -81.9% ± 13.3 |
| boss reached | 99.9% ± 0.2 | 89.3% ± 4.2 | -10.7% ± 4.2 | 89.3% ± 4.2 | -10.6% ± 4.1 |
| chakra at boss | 9.60 ± 0.28 | 9.29 ± 0.50 | -0.31 ± 0.45 | 3.84 ± 1.06 | -5.76 ± 0.81 |
| stall turns on maps 1-2 (killable last enemy left alive) | 15.69 ± 9.49 | 0.00 ± 0.00 | -15.69 ± 9.49 | 0.00 ± 0.00 | -15.69 ± 9.49 |
| stall turns on the boss map, before the boss | 20.59 ± 2.93 | 16.38 ± 2.93 | -4.21 ± 3.40 | 0.00 ± 0.00 | -20.59 ± 2.93 |
| episodes with a stall on maps 1-2 | 100.0% ± 0.0 | 0.0% ± 0.0 | -100.0% ± 0.0 | 0.0% ± 0.0 | -100.0% ± 0.0 |
| dmg taken on boss map | 13,430 ± 2,440 | 17,345 ± 2,275 | 3,915 ± 788 | 26,753 ± 512 | 13,323 ± 2,664 |
| boss-map dmg / phase | 1,352 ± 217 | 1,723 ± 284 | 371 ± 241 | 4,595 ± 325 | 3,243 ± 486 |
| turns | 73.17 ± 11.17 | 59.82 ± 2.82 | -13.35 ± 10.64 | 46.25 ± 3.03 | -26.91 ± 10.47 |
| overridden turns / episode | - | 4.54 ± 0.14 | - | 5.40 ± 0.19 | - |

## PPO (jitter), procedural (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 49.5% ± 4.9 | 32.7% ± 6.5 | -16.8% ± 3.9 | 3.1% ± 1.0 | -46.4% ± 5.2 |
| clear rate given boss reached | 61.7% ± 9.7 | 43.9% ± 10.0 | -17.9% ± 5.6 | 3.8% ± 1.2 | -57.9% ± 10.1 |
| boss reached | 80.6% ± 6.1 | 74.7% ± 3.5 | -5.9% ± 4.3 | 80.5% ± 3.0 | -0.1% ± 4.5 |
| chakra at boss | 7.23 ± 0.20 | 6.35 ± 0.11 | -0.87 ± 0.19 | 3.38 ± 0.24 | -3.85 ± 0.40 |
| stall turns on maps 1-2 (killable last enemy left alive) | 27.31 ± 9.80 | 0.00 ± 0.00 | -27.31 ± 9.80 | 0.00 ± 0.00 | -27.31 ± 9.80 |
| stall turns on the boss map, before the boss | 21.48 ± 9.60 | 21.09 ± 4.47 | -0.39 ± 8.33 | 0.00 ± 0.00 | -21.48 ± 9.60 |
| episodes with a stall on maps 1-2 | 98.7% ± 1.1 | 0.0% ± 0.0 | -98.7% ± 1.1 | 0.0% ± 0.0 | -98.7% ± 1.1 |
| dmg taken on boss map | 23,329 ± 2,915 | 25,323 ± 2,133 | 1,995 ± 1,025 | 26,993 ± 80 | 3,664 ± 2,856 |
| boss-map dmg / phase | 3,763 ± 147 | 3,806 ± 54 | 43 ± 102 | 5,288 ± 142 | 1,526 ± 180 |
| turns | 83.55 ± 19.14 | 59.60 ± 5.88 | -23.95 ± 17.33 | 39.33 ± 2.09 | -44.22 ± 18.53 |
| overridden turns / episode | - | 3.74 ± 0.08 | - | 4.27 ± 0.11 | - |

## P-DQN (jitter), jitter (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 97.7% ± 1.7 | 58.0% ± 11.2 | -39.7% ± 11.2 | 42.5% ± 12.5 | -55.3% ± 13.2 |
| clear rate given boss reached | 97.7% ± 1.7 | 73.2% ± 13.9 | -24.5% ± 14.0 | 53.4% ± 14.4 | -44.3% ± 15.1 |
| boss reached | 100.0% ± 0.0 | 79.2% ± 3.3 | -20.8% ± 3.3 | 79.3% ± 3.2 | -20.7% ± 3.2 |
| chakra at boss | 6.75 ± 1.71 | 5.75 ± 2.15 | -1.00 ± 0.61 | 3.70 ± 0.51 | -3.05 ± 1.97 |
| stall turns on maps 1-2 (killable last enemy left alive) | 13.92 ± 3.83 | 0.00 ± 0.00 | -13.92 ± 3.83 | 0.00 ± 0.00 | -13.92 ± 3.83 |
| stall turns on the boss map, before the boss | 5.78 ± 9.55 | 4.47 ± 5.73 | -1.31 ± 4.16 | 0.00 ± 0.00 | -5.78 ± 9.55 |
| episodes with a stall on maps 1-2 | 99.9% ± 0.2 | 0.0% ± 0.0 | -99.9% ± 0.2 | 0.0% ± 0.0 | -99.9% ± 0.2 |
| dmg taken on boss map | 21,064 ± 2,205 | 25,737 ± 2,444 | 4,673 ± 3,023 | 27,783 ± 678 | 6,719 ± 2,770 |
| boss-map dmg / phase | 2,144 ± 353 | 2,267 ± 321 | 123 ± 76 | 2,630 ± 114 | 487 ± 358 |
| turns | 66.49 ± 2.86 | 56.88 ± 2.68 | -9.61 ± 2.48 | 54.58 ± 1.09 | -11.91 ± 2.92 |
| overridden turns / episode | - | 2.88 ± 0.35 | - | 3.29 ± 0.23 | - |

## P-DQN (jitter), procedural (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 5.8% ± 2.0 | 4.9% ± 1.3 | -0.9% ± 1.1 | 2.5% ± 1.0 | -3.3% ± 2.4 |
| clear rate given boss reached | 9.4% ± 2.5 | 7.7% ± 1.8 | -1.7% ± 1.6 | 4.1% ± 2.0 | -5.3% ± 3.7 |
| boss reached | 61.3% ± 7.3 | 63.4% ± 5.5 | 2.1% ± 8.4 | 63.6% ± 5.5 | 2.3% ± 8.4 |
| chakra at boss | 6.32 ± 0.36 | 5.46 ± 0.41 | -0.86 ± 0.31 | 4.00 ± 0.11 | -2.32 ± 0.42 |
| stall turns on maps 1-2 (killable last enemy left alive) | 14.42 ± 3.41 | 0.00 ± 0.00 | -14.42 ± 3.41 | 0.00 ± 0.00 | -14.42 ± 3.41 |
| stall turns on the boss map, before the boss | 3.04 ± 1.54 | 3.62 ± 1.79 | 0.57 ± 0.81 | 0.00 ± 0.00 | -3.04 ± 1.54 |
| episodes with a stall on maps 1-2 | 87.4% ± 4.8 | 0.0% ± 0.0 | -87.4% ± 4.8 | 0.0% ± 0.0 | -87.4% ± 4.8 |
| dmg taken on boss map | 28,646 ± 397 | 28,943 ± 387 | 297 ± 177 | 28,370 ± 240 | -275 ± 218 |
| boss-map dmg / phase | 3,392 ± 116 | 3,311 ± 154 | -81 ± 96 | 3,660 ± 155 | 268 ± 143 |
| turns | 61.63 ± 4.59 | 49.06 ± 2.68 | -12.57 ± 2.43 | 45.95 ± 1.74 | -15.68 ± 2.99 |
| overridden turns / episode | - | 2.26 ± 0.26 | - | 2.60 ± 0.31 | - |

## PPO (mixed, 10M), jitter (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 99.5% ± 0.8 | 87.1% ± 9.2 | -12.5% ± 8.4 | 13.4% ± 5.1 | -86.1% ± 5.0 |
| clear rate given boss reached | 99.7% ± 0.7 | 93.6% ± 6.2 | -6.1% ± 5.9 | 14.4% ± 5.3 | -85.3% ± 5.7 |
| boss reached | 99.8% ± 0.6 | 92.9% ± 4.0 | -6.9% ± 3.8 | 92.9% ± 4.0 | -6.9% ± 3.8 |
| chakra at boss | 8.49 ± 0.30 | 8.72 ± 0.69 | 0.23 ± 0.64 | 3.34 ± 0.51 | -5.15 ± 0.54 |
| stall turns on maps 1-2 (killable last enemy left alive) | 14.00 ± 3.65 | 0.00 ± 0.00 | -14.00 ± 3.65 | 0.00 ± 0.00 | -14.00 ± 3.65 |
| stall turns on the boss map, before the boss | 13.69 ± 2.31 | 14.44 ± 3.91 | 0.75 ± 3.15 | 0.00 ± 0.00 | -13.69 ± 2.31 |
| episodes with a stall on maps 1-2 | 99.9% ± 0.4 | 0.0% ± 0.0 | -99.9% ± 0.4 | 0.0% ± 0.0 | -99.9% ± 0.4 |
| dmg taken on boss map | 15,503 ± 2,127 | 19,362 ± 2,585 | 3,859 ± 1,139 | 26,812 ± 206 | 11,309 ± 2,080 |
| boss-map dmg / phase | 2,015 ± 324 | 2,045 ± 465 | 30 ± 283 | 4,749 ± 170 | 2,734 ± 343 |
| turns | 66.31 ± 2.88 | 58.13 ± 4.59 | -8.18 ± 4.67 | 45.70 ± 2.01 | -20.61 ± 3.34 |
| overridden turns / episode | - | 4.67 ± 0.11 | - | 5.58 ± 0.18 | - |

## PPO (mixed, 10M), procedural (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 88.5% ± 3.2 | 43.9% ± 4.8 | -44.6% ± 6.0 | 10.1% ± 4.8 | -78.5% ± 3.2 |
| clear rate given boss reached | 91.5% ± 3.1 | 53.6% ± 3.7 | -38.0% ± 4.5 | 12.1% ± 5.5 | -79.4% ± 3.0 |
| boss reached | 96.7% ± 1.0 | 81.9% ± 4.4 | -14.8% ± 5.2 | 82.9% ± 4.3 | -13.9% ± 5.1 |
| chakra at boss | 9.08 ± 0.16 | 7.53 ± 0.17 | -1.55 ± 0.16 | 4.79 ± 0.67 | -4.28 ± 0.59 |
| stall turns on maps 1-2 (killable last enemy left alive) | 25.55 ± 3.89 | 0.00 ± 0.00 | -25.55 ± 3.89 | 0.00 ± 0.00 | -25.55 ± 3.89 |
| stall turns on the boss map, before the boss | 8.65 ± 3.61 | 10.25 ± 2.01 | 1.59 ± 2.60 | 0.00 ± 0.00 | -8.65 ± 3.61 |
| episodes with a stall on maps 1-2 | 99.8% ± 0.2 | 0.0% ± 0.0 | -99.8% ± 0.2 | 0.0% ± 0.0 | -99.8% ± 0.2 |
| dmg taken on boss map | 17,744 ± 826 | 23,538 ± 459 | 5,794 ± 644 | 26,609 ± 259 | 8,865 ± 748 |
| boss-map dmg / phase | 3,962 ± 237 | 3,577 ± 192 | -385 ± 184 | 5,193 ± 108 | 1,232 ± 174 |
| turns | 69.68 ± 6.38 | 49.98 ± 3.21 | -19.70 ± 5.37 | 40.80 ± 1.76 | -28.88 ± 6.09 |
| overridden turns / episode | - | 3.98 ± 0.13 | - | 4.55 ± 0.15 | - |

## P-DQN (mixed, 10M), jitter (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 86.4% ± 9.1 | 65.1% ± 6.8 | -21.3% ± 13.6 | 6.3% ± 8.5 | -80.1% ± 8.5 |
| clear rate given boss reached | 90.1% ± 7.2 | 84.1% ± 6.3 | -6.0% ± 3.5 | 9.2% ± 14.3 | -80.9% ± 10.3 |
| boss reached | 95.8% ± 4.1 | 77.8% ± 12.8 | -18.0% ± 13.9 | 77.8% ± 12.8 | -18.0% ± 13.9 |
| chakra at boss | 9.05 ± 0.35 | 9.01 ± 0.31 | -0.03 ± 0.15 | 3.50 ± 0.41 | -5.55 ± 0.69 |
| stall turns on maps 1-2 (killable last enemy left alive) | 14.23 ± 4.64 | 0.00 ± 0.00 | -14.23 ± 4.64 | 0.00 ± 0.00 | -14.23 ± 4.64 |
| stall turns on the boss map, before the boss | 17.70 ± 4.74 | 14.76 ± 2.42 | -2.94 ± 4.93 | 0.00 ± 0.00 | -17.70 ± 4.74 |
| episodes with a stall on maps 1-2 | 98.9% ± 1.8 | 0.0% ± 0.0 | -98.9% ± 1.8 | 0.0% ± 0.0 | -98.9% ± 1.8 |
| dmg taken on boss map | 23,290 ± 1,819 | 24,468 ± 1,382 | 1,178 ± 737 | 27,833 ± 483 | 4,543 ± 1,808 |
| boss-map dmg / phase | 2,013 ± 291 | 2,024 ± 173 | 11 ± 151 | 3,991 ± 626 | 1,978 ± 574 |
| turns | 71.80 ± 7.27 | 59.59 ± 7.15 | -12.22 ± 8.56 | 46.39 ± 5.04 | -25.41 ± 6.96 |
| overridden turns / episode | - | 2.80 ± 0.50 | - | 3.56 ± 0.60 | - |

## P-DQN (mixed, 10M), procedural (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 24.1% ± 4.5 | 18.3% ± 2.9 | -5.7% ± 3.2 | 2.7% ± 2.4 | -21.4% ± 5.7 |
| clear rate given boss reached | 30.3% ± 4.6 | 24.7% ± 4.0 | -5.6% ± 3.8 | 3.5% ± 3.0 | -26.9% ± 6.2 |
| boss reached | 79.1% ± 3.3 | 74.3% ± 4.6 | -4.9% ± 4.7 | 75.4% ± 5.8 | -3.7% ± 5.8 |
| chakra at boss | 7.42 ± 0.40 | 6.71 ± 0.17 | -0.71 ± 0.29 | 3.59 ± 0.28 | -3.84 ± 0.52 |
| stall turns on maps 1-2 (killable last enemy left alive) | 27.23 ± 13.78 | 0.00 ± 0.00 | -27.23 ± 13.78 | 0.00 ± 0.00 | -27.23 ± 13.78 |
| stall turns on the boss map, before the boss | 16.93 ± 6.98 | 15.42 ± 8.24 | -1.51 ± 2.30 | 0.00 ± 0.00 | -16.93 ± 6.98 |
| episodes with a stall on maps 1-2 | 95.7% ± 1.4 | 0.0% ± 0.0 | -95.7% ± 1.4 | 0.0% ± 0.0 | -95.7% ± 1.4 |
| dmg taken on boss map | 28,399 ± 1,466 | 28,911 ± 1,251 | 512 ± 575 | 27,644 ± 369 | -755 ± 1,123 |
| boss-map dmg / phase | 3,235 ± 255 | 3,217 ± 401 | -17 ± 147 | 4,385 ± 512 | 1,151 ± 261 |
| turns | 90.18 ± 20.27 | 63.78 ± 12.18 | -26.39 ± 11.84 | 49.93 ± 5.73 | -40.25 ± 14.86 |
| overridden turns / episode | - | 2.83 ± 0.17 | - | 3.29 ± 0.17 | - |

## PPO (no heal reward), jitter (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 99.2% ± 0.8 | 79.2% ± 5.9 | -20.0% ± 5.9 | 7.6% ± 5.1 | -91.6% ± 5.3 |
| clear rate given boss reached | 99.7% ± 0.5 | 89.5% ± 6.5 | -10.2% ± 6.3 | 8.7% ± 6.1 | -91.1% ± 5.9 |
| boss reached | 99.5% ± 0.8 | 88.5% ± 3.9 | -10.9% ± 3.6 | 88.9% ± 3.6 | -10.6% ± 3.4 |
| chakra at boss | 9.26 ± 0.37 | 9.00 ± 0.46 | -0.25 ± 0.50 | 3.30 ± 0.19 | -5.95 ± 0.52 |
| stall turns on maps 1-2 (killable last enemy left alive) | 8.99 ± 2.40 | 0.00 ± 0.00 | -8.99 ± 2.40 | 0.00 ± 0.00 | -8.99 ± 2.40 |
| stall turns on the boss map, before the boss | 19.77 ± 2.25 | 16.59 ± 2.64 | -3.18 ± 2.03 | 0.00 ± 0.00 | -19.77 ± 2.25 |
| episodes with a stall on maps 1-2 | 99.7% ± 0.7 | 0.0% ± 0.0 | -99.7% ± 0.7 | 0.0% ± 0.0 | -99.7% ± 0.7 |
| dmg taken on boss map | 13,816 ± 1,889 | 18,252 ± 1,422 | 4,436 ± 2,899 | 27,068 ± 243 | 13,252 ± 2,006 |
| boss-map dmg / phase | 1,426 ± 222 | 1,828 ± 210 | 402 ± 355 | 4,743 ± 231 | 3,317 ± 405 |
| turns | 65.72 ± 4.62 | 58.63 ± 2.79 | -7.09 ± 3.52 | 44.26 ± 1.47 | -21.46 ± 5.68 |
| overridden turns / episode | - | 4.53 ± 0.05 | - | 5.38 ± 0.11 | - |

## PPO (no heal reward), procedural (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 48.7% ± 5.0 | 34.5% ± 5.2 | -14.1% ± 5.2 | 2.9% ± 1.5 | -45.7% ± 5.5 |
| clear rate given boss reached | 57.7% ± 6.4 | 44.7% ± 3.8 | -13.0% ± 4.9 | 3.6% ± 2.0 | -54.1% ± 7.9 |
| boss reached | 84.4% ± 3.9 | 77.1% ± 6.8 | -7.3% ± 7.9 | 81.2% ± 5.3 | -3.2% ± 7.4 |
| chakra at boss | 7.04 ± 0.50 | 6.52 ± 0.31 | -0.51 ± 0.43 | 3.34 ± 0.46 | -3.70 ± 0.76 |
| stall turns on maps 1-2 (killable last enemy left alive) | 19.63 ± 9.34 | 0.00 ± 0.00 | -19.63 ± 9.34 | 0.00 ± 0.00 | -19.63 ± 9.34 |
| stall turns on the boss map, before the boss | 15.30 ± 7.13 | 15.91 ± 6.89 | 0.60 ± 2.82 | 0.00 ± 0.00 | -15.30 ± 7.13 |
| episodes with a stall on maps 1-2 | 98.7% ± 1.2 | 0.0% ± 0.0 | -98.7% ± 1.2 | 0.0% ± 0.0 | -98.7% ± 1.2 |
| dmg taken on boss map | 23,457 ± 966 | 24,706 ± 775 | 1,249 ± 651 | 27,002 ± 97 | 3,546 ± 1,024 |
| boss-map dmg / phase | 3,830 ± 117 | 3,769 ± 105 | -61 ± 94 | 5,292 ± 201 | 1,462 ± 275 |
| turns | 70.62 ± 13.35 | 54.63 ± 6.20 | -15.99 ± 9.85 | 39.73 ± 1.20 | -30.90 ± 13.93 |
| overridden turns / episode | - | 3.79 ± 0.16 | - | 4.33 ± 0.19 | - |

## PPO (chakra reset), jitter (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 100.0% ± 0.0 | 94.5% ± 3.2 | -5.5% ± 3.2 | 1.7% ± 4.8 | -98.3% ± 4.8 |
| clear rate given boss reached | 100.0% ± 0.0 | 99.9% ± 0.2 | -0.1% ± 0.2 | 1.8% ± 4.9 | -98.2% ± 4.9 |
| boss reached | 100.0% ± 0.0 | 94.6% ± 3.1 | -5.4% ± 3.1 | 94.6% ± 3.1 | -5.4% ± 3.1 |
| chakra at boss | 9.51 ± 0.31 | 9.44 ± 0.35 | -0.07 ± 0.11 | 2.09 ± 0.36 | -7.42 ± 0.56 |
| stall turns on maps 1-2 (killable last enemy left alive) | 8.14 ± 3.54 | 0.00 ± 0.00 | -8.14 ± 3.54 | 0.00 ± 0.00 | -8.14 ± 3.54 |
| stall turns on the boss map, before the boss | 17.94 ± 2.70 | 16.69 ± 2.03 | -1.25 ± 0.83 | 0.00 ± 0.00 | -17.94 ± 2.70 |
| episodes with a stall on maps 1-2 | 99.8% ± 0.4 | 0.0% ± 0.0 | -99.8% ± 0.4 | 0.0% ± 0.0 | -99.8% ± 0.4 |
| dmg taken on boss map | 12,548 ± 1,571 | 14,712 ± 3,116 | 2,164 ± 2,129 | 26,850 ± 140 | 14,302 ± 1,554 |
| boss-map dmg / phase | 1,230 ± 228 | 1,409 ± 347 | 178 ± 174 | 5,488 ± 675 | 4,258 ± 752 |
| turns | 66.80 ± 3.61 | 59.13 ± 1.09 | -7.67 ± 4.34 | 42.10 ± 3.72 | -24.70 ± 6.54 |
| overridden turns / episode | - | 4.34 ± 0.26 | - | 5.28 ± 0.28 | - |

## PPO (chakra reset), procedural (5 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 45.3% ± 7.2 | 36.7% ± 2.7 | -8.5% ± 5.7 | 1.7% ± 0.9 | -43.6% ± 6.6 |
| clear rate given boss reached | 50.1% ± 6.8 | 46.7% ± 3.7 | -3.4% ± 4.2 | 2.0% ± 1.0 | -48.1% ± 6.1 |
| boss reached | 90.3% ± 2.9 | 78.8% ± 4.6 | -11.5% ± 4.4 | 82.2% ± 6.0 | -8.1% ± 5.2 |
| chakra at boss | 6.76 ± 0.46 | 6.61 ± 0.41 | -0.15 ± 0.11 | 3.33 ± 0.23 | -3.43 ± 0.36 |
| stall turns on maps 1-2 (killable last enemy left alive) | 13.56 ± 3.66 | 0.00 ± 0.00 | -13.56 ± 3.66 | 0.00 ± 0.00 | -13.56 ± 3.66 |
| stall turns on the boss map, before the boss | 18.65 ± 5.01 | 16.42 ± 5.09 | -2.23 ± 3.61 | 0.00 ± 0.00 | -18.65 ± 5.01 |
| episodes with a stall on maps 1-2 | 98.5% ± 0.8 | 0.0% ± 0.0 | -98.5% ± 0.8 | 0.0% ± 0.0 | -98.5% ± 0.8 |
| dmg taken on boss map | 23,988 ± 1,221 | 24,565 ± 827 | 577 ± 647 | 27,166 ± 115 | 3,177 ± 1,190 |
| boss-map dmg / phase | 3,600 ± 263 | 3,631 ± 271 | 31 ± 113 | 5,201 ± 199 | 1,601 ± 216 |
| turns | 71.63 ± 8.69 | 55.26 ± 6.12 | -16.36 ± 4.53 | 39.69 ± 1.93 | -31.94 ± 7.39 |
| overridden turns / episode | - | 3.71 ± 0.11 | - | 4.25 ± 0.15 | - |

## PPO (mixed, chakra reset), jitter (3 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 99.7% ± 0.0 | 91.9% ± 6.2 | -7.8% ± 6.2 | 0.1% ± 0.5 | -99.6% ± 0.5 |
| clear rate given boss reached | 100.0% ± 0.0 | 99.2% ± 2.2 | -0.8% ± 2.2 | 0.1% ± 0.5 | -99.9% ± 0.5 |
| boss reached | 99.7% ± 0.0 | 92.7% ± 7.6 | -7.0% ± 7.6 | 92.7% ± 7.6 | -7.0% ± 7.6 |
| chakra at boss | 9.43 ± 0.48 | 9.39 ± 0.49 | -0.04 ± 0.03 | 2.02 ± 0.34 | -7.41 ± 0.70 |
| stall turns on maps 1-2 (killable last enemy left alive) | 15.86 ± 13.24 | 0.00 ± 0.00 | -15.86 ± 13.24 | 0.00 ± 0.00 | -15.86 ± 13.24 |
| stall turns on the boss map, before the boss | 18.98 ± 2.30 | 17.36 ± 1.40 | -1.61 ± 1.98 | 0.00 ± 0.00 | -18.98 ± 2.30 |
| episodes with a stall on maps 1-2 | 99.9% ± 0.5 | 0.0% ± 0.0 | -99.9% ± 0.5 | 0.0% ± 0.0 | -99.9% ± 0.5 |
| dmg taken on boss map | 12,671 ± 5,468 | 14,751 ± 4,983 | 2,080 ± 797 | 27,107 ± 349 | 14,436 ± 5,815 |
| boss-map dmg / phase | 1,223 ± 416 | 1,385 ± 443 | 162 ± 82 | 5,179 ± 571 | 3,955 ± 206 |
| turns | 75.13 ± 11.97 | 60.10 ± 5.86 | -15.03 ± 8.16 | 43.46 ± 3.36 | -31.67 ± 8.61 |
| overridden turns / episode | - | 4.36 ± 0.29 | - | 5.28 ± 0.35 | - |

## PPO (mixed, chakra reset), procedural (3 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 56.8% ± 1.9 | 48.0% ± 6.6 | -8.8% ± 8.0 | 0.9% ± 1.3 | -55.9% ± 3.1 |
| clear rate given boss reached | 58.6% ± 2.1 | 55.8% ± 5.9 | -2.8% ± 7.3 | 1.0% ± 1.5 | -57.6% ± 2.4 |
| boss reached | 96.9% ± 4.1 | 86.0% ± 5.4 | -10.9% ± 2.7 | 87.9% ± 2.1 | -9.0% ± 2.5 |
| chakra at boss | 7.56 ± 0.20 | 7.43 ± 0.07 | -0.13 ± 0.24 | 3.28 ± 0.22 | -4.29 ± 0.25 |
| stall turns on maps 1-2 (killable last enemy left alive) | 24.43 ± 15.01 | 0.00 ± 0.00 | -24.43 ± 15.01 | 0.00 ± 0.00 | -24.43 ± 15.01 |
| stall turns on the boss map, before the boss | 17.90 ± 7.56 | 17.59 ± 10.66 | -0.32 ± 4.64 | 0.00 ± 0.00 | -17.90 ± 7.56 |
| episodes with a stall on maps 1-2 | 99.9% ± 0.5 | 0.0% ± 0.0 | -99.9% ± 0.5 | 0.0% ± 0.0 | -99.9% ± 0.5 |
| dmg taken on boss map | 22,515 ± 851 | 23,320 ± 926 | 805 ± 713 | 27,073 ± 30 | 4,558 ± 875 |
| boss-map dmg / phase | 3,319 ± 221 | 3,395 ± 29 | 75 ± 227 | 5,426 ± 66 | 2,106 ± 281 |
| turns | 80.38 ± 23.48 | 56.77 ± 13.35 | -23.61 ± 10.19 | 40.68 ± 2.87 | -39.70 ± 20.71 |
| overridden turns / episode | - | 3.79 ± 0.05 | - | 4.38 ± 0.05 | - |

## PPO (limited move), jitter (3 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 99.9% ± 0.5 | 97.7% ± 6.5 | -2.2% ± 6.7 | 70.9% ± 37.9 | -29.0% ± 37.7 |
| clear rate given boss reached | 99.9% ± 0.5 | 97.7% ± 6.5 | -2.2% ± 6.7 | 70.9% ± 37.9 | -29.0% ± 37.7 |
| boss reached | 100.0% ± 0.0 | 100.0% ± 0.0 | 0.0% ± 0.0 | 100.0% ± 0.0 | 0.0% ± 0.0 |
| chakra at boss | 8.70 ± 1.10 | 8.13 ± 2.05 | -0.57 ± 0.95 | 6.91 ± 3.26 | -1.78 ± 2.16 |
| stall turns on maps 1-2 (killable last enemy left alive) | 7.32 ± 5.09 | 2.31 ± 1.90 | -5.01 ± 3.53 | 2.31 ± 1.90 | -5.01 ± 3.53 |
| stall turns on the boss map, before the boss | 2.33 ± 1.20 | 2.61 ± 2.10 | 0.28 ± 1.22 | 0.26 ± 0.56 | -2.07 ± 0.71 |
| episodes with a stall on maps 1-2 | 91.2% ± 29.2 | 66.4% ± 29.9 | -24.8% ± 4.2 | 66.4% ± 29.9 | -24.8% ± 4.2 |
| dmg taken on boss map | 8,307 ± 2,949 | 10,040 ± 362 | 1,732 ± 2,886 | 16,984 ± 7,072 | 8,677 ± 10,003 |
| boss-map dmg / phase | 803 ± 297 | 956 ± 56 | 153 ± 243 | 1,591 ± 736 | 788 ± 1,032 |
| turns | 99.06 ± 8.57 | 94.90 ± 5.66 | -4.16 ± 2.95 | 94.32 ± 2.83 | -4.74 ± 6.06 |
| overridden turns / episode | - | 4.47 ± 2.80 | - | 5.54 ± 2.94 | - |

## PPO (limited move), procedural (3 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 15.4% ± 17.7 | 17.3% ± 22.3 | 1.9% ± 5.1 | 6.9% ± 9.6 | -8.6% ± 10.2 |
| clear rate given boss reached | 16.7% ± 17.5 | 18.6% ± 21.8 | 1.9% ± 5.1 | 7.0% ± 9.8 | -9.7% ± 9.1 |
| boss reached | 90.7% ± 21.1 | 90.8% ± 22.1 | 0.1% ± 2.1 | 98.0% ± 2.5 | 7.3% ± 18.6 |
| chakra at boss | 6.64 ± 0.80 | 6.71 ± 0.90 | 0.07 ± 0.11 | 5.58 ± 0.89 | -1.06 ± 0.23 |
| stall turns on maps 1-2 (killable last enemy left alive) | 8.74 ± 2.43 | 2.13 ± 0.25 | -6.62 ± 2.53 | 2.13 ± 0.25 | -6.62 ± 2.53 |
| stall turns on the boss map, before the boss | 10.92 ± 23.53 | 12.90 ± 29.90 | 1.98 ± 6.37 | 0.21 ± 0.24 | -10.71 ± 23.49 |
| episodes with a stall on maps 1-2 | 89.0% ± 7.4 | 68.6% ± 8.3 | -20.4% ± 1.0 | 68.6% ± 8.3 | -20.4% ± 1.0 |
| dmg taken on boss map | 26,622 ± 2,570 | 26,543 ± 2,991 | -79 ± 469 | 27,090 ± 1,205 | 468 ± 1,630 |
| boss-map dmg / phase | 2,949 ± 423 | 2,939 ± 448 | -10 ± 76 | 3,126 ± 322 | 177 ± 167 |
| turns | 102.74 ± 18.69 | 98.74 ± 23.81 | -4.00 ± 6.22 | 87.66 ± 5.29 | -15.08 ± 21.08 |
| overridden turns / episode | - | 4.47 ± 0.27 | - | 5.26 ± 0.37 | - |

## PPO (relational obs), jitter (3 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 99.6% ± 1.9 | 80.0% ± 26.9 | -19.6% ± 28.6 | 7.8% ± 1.7 | -91.8% ± 2.9 |
| clear rate given boss reached | 99.8% ± 1.0 | 88.3% ± 21.8 | -11.4% ± 22.6 | 8.6% ± 2.4 | -91.1% ± 2.5 |
| boss reached | 99.8% ± 1.0 | 90.3% ± 8.4 | -9.4% ± 9.2 | 90.3% ± 8.4 | -9.4% ± 9.2 |
| chakra at boss | 9.49 ± 0.76 | 9.42 ± 0.90 | -0.07 ± 1.12 | 3.30 ± 0.50 | -6.19 ± 0.26 |
| stall turns on maps 1-2 (killable last enemy left alive) | 13.68 ± 3.71 | 0.00 ± 0.00 | -13.68 ± 3.71 | 0.00 ± 0.00 | -13.68 ± 3.71 |
| stall turns on the boss map, before the boss | 21.01 ± 5.99 | 17.39 ± 4.39 | -3.63 ± 5.73 | 0.00 ± 0.00 | -21.01 ± 5.99 |
| episodes with a stall on maps 1-2 | 99.9% ± 0.5 | 0.0% ± 0.0 | -99.9% ± 0.5 | 0.0% ± 0.0 | -99.9% ± 0.5 |
| dmg taken on boss map | 13,553 ± 3,456 | 17,888 ± 4,994 | 4,335 ± 8,044 | 27,154 ± 280 | 13,601 ± 3,689 |
| boss-map dmg / phase | 1,369 ± 559 | 1,690 ± 592 | 320 ± 788 | 4,603 ± 594 | 3,234 ± 254 |
| turns | 72.32 ± 13.92 | 60.40 ± 7.47 | -11.92 ± 11.08 | 45.60 ± 3.43 | -26.72 ± 11.52 |
| overridden turns / episode | - | 4.49 ± 0.43 | - | 5.38 ± 0.51 | - |

## PPO (relational obs), procedural (3 seeds)

| metric | normal | no-stall 1-2 | change | no-stall all | change |
|---|---|---|---|---|---|
| clear rate | 47.2% ± 9.9 | 33.0% ± 5.0 | -14.2% ± 6.0 | 1.8% ± 2.1 | -45.4% ± 7.9 |
| clear rate given boss reached | 51.3% ± 13.5 | 40.5% ± 5.6 | -10.7% ± 8.0 | 2.1% ± 2.4 | -49.2% ± 11.1 |
| boss reached | 92.2% ± 5.6 | 81.4% ± 9.1 | -10.8% ± 7.2 | 84.8% ± 6.6 | -7.4% ± 8.0 |
| chakra at boss | 6.47 ± 1.50 | 6.14 ± 0.50 | -0.33 ± 1.04 | 3.16 ± 0.56 | -3.31 ± 1.10 |
| stall turns on maps 1-2 (killable last enemy left alive) | 16.99 ± 11.92 | 0.00 ± 0.00 | -16.99 ± 11.92 | 0.00 ± 0.00 | -16.99 ± 11.92 |
| stall turns on the boss map, before the boss | 14.06 ± 6.80 | 12.80 ± 8.55 | -1.26 ± 10.36 | 0.00 ± 0.00 | -14.06 ± 6.80 |
| episodes with a stall on maps 1-2 | 99.6% ± 0.5 | 0.0% ± 0.0 | -99.6% ± 0.5 | 0.0% ± 0.0 | -99.6% ± 0.5 |
| dmg taken on boss map | 24,141 ± 1,677 | 25,447 ± 643 | 1,306 ± 1,819 | 27,049 ± 227 | 2,907 ± 1,511 |
| boss-map dmg / phase | 3,976 ± 81 | 3,934 ± 69 | -42 ± 17 | 5,302 ± 163 | 1,326 ± 225 |
| turns | 68.17 ± 18.06 | 52.63 ± 5.49 | -15.54 ± 22.07 | 40.40 ± 3.46 | -27.77 ± 18.64 |
| overridden turns / episode | - | 3.83 ± 0.25 | - | 4.39 ± 0.34 | - |
