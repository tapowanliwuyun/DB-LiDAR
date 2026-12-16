# DB-LiDAR

DB-LiDAR re-simulates LiDAR scans in dynamic driving scenes using Gaussian representations. It models LiDAR intensity and ray-drop, adapts Gaussian density to LiDAR observations, and reconstructs non-rigid dynamic instances.

![DB-LiDAR overview](fig/overview.png)

## Method

- **DB-NGR** predicts intensity and ray-drop using measurement-condition and scene-response branches.
- **LADC** adapts anchor growth and pruning thresholds using LiDAR range and incidence geometry.
- **Dynamic instance reconstruction** combines an Instance-Conditioned Deformation Field (ICDF) with Spatiotemporal Consistency Regularization (STCR).

## Workflow

Input LiDAR sequences are decomposed into a static background and dynamic instances. Gaussian attributes and density are optimized from range-view reconstruction, while ICDF and STCR model non-rigid instance motion. Laser beam splatting renders the resulting scene as LiDAR range views.
