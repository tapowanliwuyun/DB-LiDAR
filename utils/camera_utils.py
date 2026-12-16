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

from scene.cameras import Camera
import numpy as np

WARNED = False

def loadCam(args, id, cam_info, resolution_scale):
    

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    

    
    

    

    
    loaded_mask = None

    
    
    
    gt_image = np.transpose(cam_info.image, (2, 0, 1)) 

    return Camera(colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, 
                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, 
                  image=gt_image, gt_alpha_mask=loaded_mask, img_mask=cam_info.img_mask,
                  image_name=cam_info.image_name, uid=id, beam_inclinations =cam_info.beam_inclinations,lidar_center=cam_info.lidar_center,original_lidar_center=cam_info.original_lidar_center ,data_device=args.data_device)

def cameraList_from_camInfos(cam_infos, resolution_scale, args):
    camera_list = []

    for id, c in enumerate(cam_infos):
        camera_list.append(loadCam(args, id, c, resolution_scale))

    return camera_list
