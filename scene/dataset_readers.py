#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from typing import NamedTuple
import numpy as np
from utils.sh_utils import SH2RGB
from scene.gaussian_model import BasicPointCloud

class CameraInfo(NamedTuple):
    uid: int
    R: np.array
    T: np.array
    FovY: np.array
    FovX: np.array
    image: np.array
    image_name: str
    beam_inclinations: np.array
    lidar_center: np.array
    img_mask: np.array
    original_lidar_center: np.array

class SceneInfo(NamedTuple):
    point_cloud: BasicPointCloud
    train_cameras: list
    test_cameras: list
    total_cameras: list




























def GT_readCamerasFromTransforms(model_id, waymo_dynamic_model):
    
    cam_infos = []

    
    W_lidar, H_lidar = waymo_dynamic_model.get_lidar_res()
    beam_inclinations = waymo_dynamic_model.get_beam_inclination()
    all_frame_num = waymo_dynamic_model.get_frames_nums()

    
    
    
    if model_id == 0:
        occured_frames = [i for i in range(all_frame_num)]
    else:
        occured_frames = waymo_dynamic_model.get_obj_frames(model_id)

    
    if len(occured_frames) < 1:
        return None, None


    
    
    

    all_l2w = waymo_dynamic_model.getlidar2world()

    
    for idx in range(all_frame_num):
        
        if idx not in occured_frames:
            continue

        
        FovX = 2
        FovY = 2

        
        l2w = all_l2w[idx]
        w2l = np.linalg.inv(l2w)

        if model_id == 0:
            
            
            R = np.transpose(w2l[:3, :3])
            T = w2l[:3, 3]
            
            img_mask = waymo_dynamic_model.get_mask(idx)
        else:
            
            
            object2lidar = waymo_dynamic_model.get_obj2lidar(idx, model_id)
            lidar2object = np.linalg.inv(object2lidar)

            
            R = np.transpose(object2lidar[:3, :3])
            T = object2lidar[:3, 3]
            
            img_mask = np.ones((H_lidar, W_lidar))

        
        lidar_center_zero = np.zeros([1, 3], dtype=np.float32)
        
        lidar_center = (np.pad(lidar_center_zero , ((0, 0), (0, 1)), constant_values=1) @ l2w.T)[:, :3]
        
        original_lidar_center = (np.pad(lidar_center_zero, ((0, 0), (0, 1)), constant_values=1) @ all_l2w[idx].T)[
                                :, :3]

        
        image_lidar = waymo_dynamic_model.get_rangeview(idx)
        
        image_name = waymo_dynamic_model.frameid_2_timestep[idx]

        
        cam_infos.append(
            CameraInfo(
                uid=idx,
                R=R,
                T=T,
                FovY=FovY,
                FovX=FovX,
                image=image_lidar,
                image_name=image_name,
                beam_inclinations=beam_inclinations,
                lidar_center=lidar_center,
                img_mask=img_mask,
                original_lidar_center=original_lidar_center,
            )
        )

    
    if waymo_dynamic_model.train:
        
        if model_id == 0:
            
            pointcloud = waymo_dynamic_model.get_static_pcd()
            sample_number = 500000
        else:
            
            pointcloud = waymo_dynamic_model.get_obj_pcd(model_id)
            
            sample_number = 10000 if pointcloud.shape[0] > 10000 else pointcloud.shape[0]

        
        if pointcloud.shape[0] > sample_number:
            indices = np.random.choice(pointcloud.shape[0], sample_number, replace=False)
            pointcloud = pointcloud[indices]

        print("pointcloud number ", pointcloud.shape[0])

        
        if pointcloud.shape[0] < 1:
            return None, None
    else:
        pointcloud = None

    
    return cam_infos, pointcloud































def readGTInfo(model_id, waymo_dynamic_model):
    
    
    
    
    cam_infos, pointcloud = GT_readCamerasFromTransforms(
        model_id, waymo_dynamic_model
    )

    
    if cam_infos is None:
        return None

    
    train_cam_infos = cam_infos
    test_cam_infos = []

    
    
    
    
    num_pts = pointcloud.shape[0] if pointcloud is not None else 1
    
    shs = np.zeros((num_pts, 3))  
    
    
    pcd = BasicPointCloud(points=pointcloud, colors=SH2RGB(shs), normals=np.zeros((num_pts, 3)))

    
    
    
    
    
    
    
    scene_info = SceneInfo(
        point_cloud=pcd,
        train_cameras=train_cam_infos,
        test_cameras=test_cam_infos,
        total_cameras=cam_infos,
    )
    return scene_info


sceneLoadTypeCallbacks = {
    "GT": readGTInfo
}
