# Results

Rows are appended by `eval.py`. `@0.5` is the full grid, which is the headline metric.
`visible` is the same threshold inside the front-camera ground wedge, out to 50 m.
Distance bands and day/night/rain are full-grid slices. Rain is not exclusive of day or night.
`commit` is the git hash recorded when the run started. `seed` is the training seed.

| when | run | model | split | vehicle@0.5 | drivable@0.5 | vehicle_visible | drivable_visible | vehicle_best | drivable_best | vehicle_0_20 | vehicle_20_35 | vehicle_35_50 | vehicle_day | vehicle_night | vehicle_rain | drivable_day | drivable_night | drivable_rain | commit | seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-23 00:47:53 | phase2-ipm-resnet18 | ipm | v1.0-trainval/val | 0.1148 | 0.2244 | 0.2884 | 0.7027 | 0.1188@0.4000 | 0.3310@0.2500 | 0.1415 | 0.1246 | 0.0936 | 0.1135 | 0.1535 | 0.0991 | 0.2228 | 0.2535 | 0.2073 | 45c959ab1e7a | 42 |
| 2026-12-23 00:52:05 | phase2-view-resnet18 | view_transform | v1.0-trainval/val | 0.0408 | 0.4786 | 0.0507 | 0.6516 | 0.0639@0.2500 | 0.5036@0.3000 | 0.0674 | 0.0333 | 0.0181 | 0.0414 | 0.0186 | 0.0368 | 0.4841 | 0.3857 | 0.4472 | 45c959ab1e7a | 42 |
| 2026-12-25 10:39:48 | phase3-lss-resnet18 | lss | v1.0-trainval/val | 0.2650 | 0.5258 | 0.2724 | 0.5812 | 0.2751@0.6000 | 0.5462@0.3000 | 0.4107 | 0.2564 | 0.1467 | 0.2665 | 0.2205 | 0.2629 | 0.5276 | 0.4949 | 0.5176 | 11aa216da4ec | 42 |
| 2026-12-29 04:42:07 | phase3-lss-resnet18 rescored, cell-center labels | lss | v1.0-trainval/val | 0.2631 | 0.5208 | 0.2706 | 0.5763 | 0.2722@0.6000 | 0.5437@0.3000 | 0.4074 | 0.2554 | 0.1448 | 0.2645 | 0.2216 | 0.2615 | 0.5224 | 0.4921 | 0.5116 | 2512d6844691 | 42 |
| 2026-12-29 10:40:24 | phase4-lss-resnet18 | lss | v1.0-trainval/val | 0.2664 | 0.5228 | 0.2742 | 0.5782 | 0.2735@0.6000 | 0.5447@0.3500 | 0.4128 | 0.2585 | 0.1427 | 0.2682 | 0.2174 | 0.2577 | 0.5241 | 0.5000 | 0.5184 | b49a1dc02492 | 42 |
| 2027-01-01 07:44:37 | phase4-lss-resnet18 seed43 | lss | v1.0-trainval/val | 0.2637 | 0.5185 | 0.2713 | 0.5744 | 0.2691@0.6000 | 0.5460@0.3000 | 0.4093 | 0.2558 | 0.1418 | 0.2653 | 0.2173 | 0.2594 | 0.5196 | 0.4986 | 0.5093 | 8412303719f4 | 43 |
| 2027-01-01 08:16:43 | phase4-lss-resnet18 seed44 | lss | v1.0-trainval/val | 0.2652 | 0.5193 | 0.2728 | 0.5749 | 0.2725@0.6000 | 0.5429@0.3000 | 0.4027 | 0.2583 | 0.1465 | 0.2668 | 0.2203 | 0.2623 | 0.5203 | 0.5020 | 0.5122 | 8412303719f4 | 44 |
| 2027-01-01 10:21:10 | phase4-lss-efficientnet-b0-deep | lss | v1.0-trainval/val | 0.3185 | 0.6427 | 0.3283 | 0.7082 | 0.3352@0.7000 | 0.6506@0.3500 | 0.5306 | 0.3126 | 0.1745 | 0.3190 | 0.3026 | 0.3153 | 0.6468 | 0.5705 | 0.6014 | 8412303719f4 | 42 |
| 2027-01-01 14:05:53 | phase4-lss-depth-1-60 | lss | v1.0-trainval/val | 0.2665 | 0.5575 | 0.2743 | 0.6022 | 0.2738@0.6000 | 0.5812@0.3000 | 0.4081 | 0.2596 | 0.1534 | 0.2678 | 0.2281 | 0.2609 | 0.5590 | 0.5303 | 0.5544 | 8412303719f4 | 42 |

Phase 3 provenance: steps 0-4000 ran on 11aa216, steps 4000-35180 on a8b0fbe (resume plumbing fix only).
Phase 4 reference drivable by distance: 0.7650 / 0.6102 / 0.4271 (0-20 / 20-35 / 35-50 m).
