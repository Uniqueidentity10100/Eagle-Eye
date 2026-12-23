# Results

Rows are appended by `eval.py`. `@0.5` is the full grid, which is the headline metric.
`visible` is the same threshold inside the front-camera ground wedge, out to 50 m.
Distance bands and day/night/rain are full-grid slices. Rain is not exclusive of day or night.
`commit` is the git hash recorded when the run started. `seed` is the training seed.

| when | run | model | split | vehicle@0.5 | drivable@0.5 | vehicle_visible | drivable_visible | vehicle_best | drivable_best | vehicle_0_20 | vehicle_20_35 | vehicle_35_50 | vehicle_day | vehicle_night | vehicle_rain | drivable_day | drivable_night | drivable_rain | commit | seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-23 00:47:53 | phase2-ipm-resnet18 | ipm | v1.0-trainval/val | 0.1148 | 0.2244 | 0.2884 | 0.7027 | 0.1188@0.4000 | 0.3310@0.2500 | 0.1415 | 0.1246 | 0.0936 | 0.1135 | 0.1535 | 0.0991 | 0.2228 | 0.2535 | 0.2073 | 45c959ab1e7a | 42 |
| 2026-12-23 00:52:05 | phase2-view-resnet18 | view_transform | v1.0-trainval/val | 0.0408 | 0.4786 | 0.0507 | 0.6516 | 0.0639@0.2500 | 0.5036@0.3000 | 0.0674 | 0.0333 | 0.0181 | 0.0414 | 0.0186 | 0.0368 | 0.4841 | 0.3857 | 0.4472 | 45c959ab1e7a | 42 |
