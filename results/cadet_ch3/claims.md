| claim | verdict | numbers (mean +- sd, n) |
|---|---|---|
| A1 cloud first detection > 50 m | holds | 60.1 +- 6.0 (n=5) m |
| A2 edge first detection ~38 m, ~1.5 s after cloud | weaker | edge 53.5 +- 7.2 (n=5) m; cloud minus edge 6.6 m = 0.66 s at 10 m/s |
| A3 edge speed error ~2x cloud | reversed | edge 0.2 +- 0.2 (n=5) m/s, cloud 0.3 +- 0.1 (n=5) m/s, ratio 0.77 |
| A4 device (Orin, not like-for-like) detects within ~20 m | weaker | 36.2 +- 0.7 (n=5) m |
| A5 ordering cloud > edge > device | weaker | detection: 60.1 / 53.5 / 36.2 m; speed error: 0.26 / 0.20 / n/a (n=0) m/s (device runs with a usable estimate: 0) |
| B1 cloud detects first, stops farther, more at higher speed | weaker | cloud-device stop by speed (mean of vehicles): 20mph +15.3 m, 40mph +12.1 m, 60mph +5.2 m |
| B2 device stop at 40mph (negative = past the obstacle) | see detail | 49.5 +- 15.8 (n=15) m over vehicles; 0 of 15 runs stop within 10 m or beyond the obstacle |
| B2 device stop at 60mph (negative = past the obstacle) | see detail | 9.0 +- 26.2 (n=15) m over vehicles; 6 of 15 runs stop within 10 m or beyond the obstacle |
| B3 under the 60 ms tail the cloud advantage shrinks | holds | cloud-device stop, tail vs baseline: 20mph +10.4 vs +15.3 m, 40mph +8.9 vs +12.1 m, 60mph +2.5 vs +5.2 m |
