# Results

Rows are appended by `eval.py`. `@0.5` is the full grid, which is the headline metric.
`visible` is the same threshold inside the front-camera ground wedge, out to 50 m.
Distance bands and day/night/rain are full-grid slices. Rain is not exclusive of day or night.
`commit` is the git hash recorded when the run started. `seed` is the training seed.
A local Mac run keeps these columns and marks `run` with `[local <device> <subset>]`.

| when | run | model | split | vehicle@0.5 | drivable@0.5 | vehicle_visible | drivable_visible | vehicle_best | drivable_best | vehicle_0_20 | vehicle_20_35 | vehicle_35_50 | vehicle_day | vehicle_night | vehicle_rain | drivable_day | drivable_night | drivable_rain | commit | seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
