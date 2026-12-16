# DB-LiDAR

DB-LiDAR re-simulates LiDAR scans in dynamic driving scenes using Gaussian representations. It models LiDAR intensity and ray-drop, adapts Gaussian density to LiDAR observations, and reconstructs non-rigid dynamic instances.

![DB-LiDAR overview](fig/overview.png)



## Environment setup 
Ref to [dockerfile](https://github.com/cqf7419/LiDAR-GS/blob/dynamic/Dockerfile)

```
conda create --name dblidar python=3.10
conda activate dblidar 

pip install --no-deps lpips==0.1.6 numpy==1.23.4 scipy==1.11.1 torchvision==0.14.0

pip install tqdm opencv-python opencv-python-headless plyfile open3d tensorboard colorama imageio ninja

pip install scikit-image
```

Then 
```
pip install submodules/simple-knn (Get it from the vanilla 3dgs)

pip install submodules/diff_lidargs_rasterization

pip install submodules/diff_lidargs_surfel_rasterization
```

## Train

You can follow the data preprocessing procedure of LiDAR-GS for the Waymo dataset and then run the following commands.

```
python3 train.py -s ${data} --caseid ${caseid} --gpu ${gpu} --iterations ${iterations} -m ${output_dir}/${logdir} --max_depth 80
```

## Method

- **DB-NGR** predicts intensity and ray-drop using measurement-condition and scene-response branches.
- **LADC** adapts anchor growth and pruning thresholds using LiDAR range and incidence geometry.
- **Dynamic instance reconstruction** combines an Instance-Conditioned Deformation Field (ICDF) with Spatiotemporal Consistency Regularization (STCR).

## Workflow

Input LiDAR sequences are decomposed into a static background and dynamic instances. Gaussian attributes and density are optimized from range-view reconstruction, while ICDF and STCR model non-rigid instance motion. Laser beam splatting renders the resulting scene as LiDAR range views.

## Note
Thank you for your interest in our work! We welcome discussions and look forward to learning and growing together.

## Acknowledgments
We thank all authors from 
- [LiDAR-GS](https://github.com/cqf7419/LiDAR-GS.git) 
- [3DGS](https://github.com/graphdeco-inria/gaussian-splatting) 
- [2DGS](https://github.com/hbb1/2d-gaussian-splatting)
- [Scaffold-GS](https://github.com/city-super/Scaffold-GS)
- [Lidar-NeRF](https://github.com/tangtaogo/lidar-nerf)
- [AlignMiF](https://github.com/tangtaogo/alignmif)
- [DyNFL](https://github.com/prs-eth/Dynamic-LiDAR-Resimulation)

for presenting such an excellent work.

