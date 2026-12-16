#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr

import os


import numpy as np

import torch
import time
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import renderComposite, chamfer_distance_simple
import sys
from scene import Scene, GaussianModel
from scene.cameras import Camera

from utils.general_utils import safe_state
from tqdm import tqdm
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams
from utils.lidar_utils import (
    pano_to_lidar_with_intensities,
    PointsMeter,
    evaluate_range_view,
    range_image_metrics,
)
from utils.data_partition_utils import dataPartition_50

from typing import NamedTuple

cpu_count = os.cpu_count()
torch.set_num_threads(cpu_count)


class GaussianView(NamedTuple):
    gaussians: GaussianModel
    scene: Scene
    time_poses: dict


class TimePose(NamedTuple):
    camera_pose: np.array
    view: Camera
    valid_mask: np.array
    gt_mask: torch.Tensor


class ValidModeInfo(NamedTuple):
    model_id: int
    model_pose: np.array
    model_view: Camera
    model_gaussians: GaussianModel
    need_train: bool


def range_view_chamfer_loss(predicted_depth, predicted_valid, target_depth, target_valid,
                            beam_inclinations):
    """Compute Chamfer loss when both range views contain valid points."""
    height, width = target_depth.shape[-2:]
    device = predicted_depth.device
    dtype = predicted_depth.dtype
    columns = torch.arange(width, device=device, dtype=dtype)
    beta = -(columns - width / 2.0) / width * (2.0 * np.pi)
    alpha = beam_inclinations.to(device=device, dtype=dtype).flip(0)
    alpha = alpha[:, None].expand(height, width)
    beta = beta[None, :].expand(height, width)
    ray_directions = torch.stack(
        [
            torch.cos(alpha) * torch.cos(beta),
            torch.cos(alpha) * torch.sin(beta),
            torch.sin(alpha),
        ],
        dim=-1,
    )

    predicted_mask = predicted_valid.reshape(height, width) & (predicted_depth.reshape(height, width) > 0)
    target_mask = target_valid.reshape(height, width) & (target_depth.reshape(height, width) > 0)
    predicted_ranges = predicted_depth.reshape(height, width)[predicted_mask]
    target_ranges = target_depth.reshape(height, width)[target_mask]
    predicted_points = ray_directions[predicted_mask] * predicted_ranges[:, None]
    target_points = ray_directions[target_mask] * target_ranges[:, None]
    if predicted_points.shape[0] == 0 or target_points.shape[0] == 0:
        return None
    return chamfer_distance_simple(predicted_points, target_points)


def training(gt_dynamic_model, dataset, opt, pipe, testing_iterations, saving_iterations, debug_from, logger=None):

    model_id_list = [0]
    if gt_dynamic_model.get_dynamic_obj_id_list() is not None:
        model_id_list.extend(gt_dynamic_model.get_dynamic_obj_id_list())
    print("model_id_list ", model_id_list)

    static_views = None   
    model_id_scene_info = {}  

    
    for model_id in tqdm(model_id_list, desc="Init models", dynamic_ncols=True):
        
        model_gaussians = GaussianModel(
            dataset.feat_dim,
            dataset.n_offsets,
            dataset.voxel_size,
            dataset.update_depth,
            dataset.update_init_factor,
            dataset.update_hierachy_factor,
            dataset.ratio,
            dataset.color_channel,
        )

        
        model_scene = Scene(
            dataset,
            model_id,
            gt_dynamic_model,
            model_gaussians,
        )

        
        if model_scene.init_status:
            
            model_gaussians.training_setup(opt)

            
            
            
            
            
            time_poses = {}

            
            total_views = model_scene.getTotalCameras()
            print("total_views ", len(total_views))

            
            if model_id == 0:
                static_views = total_views

            
            for view in total_views:
                timestamp = view.image_name  

                
                camera_pose = np.eye(4)
                camera_pose[:3, :3] = np.transpose(view.R)  
                camera_pose[:3, 3] = view.T                 

                
                time_poses[timestamp] = TimePose(
                    camera_pose=camera_pose,
                    view=view,
                    valid_mask=view.img_mask,
                    gt_mask=view.original_image,
                )

            
            model_id_scene_info[model_id] = GaussianView(
                gaussians=model_gaussians,
                scene=model_scene,
                time_poses=time_poses,
            )

    test_timestamp = {
        view.image_name
        for view in static_views
        if gt_dynamic_model.global_frame_indices[view.uid] % 10 == 9
    }
    train_views = []
    test_views = []
    for scene_view in static_views:
        if scene_view.image_name in test_timestamp:
            test_views.append(scene_view)
        else:
            train_views.append(scene_view)

    
    logger.info(f"block id: {dataset.block_id}")
    logger.info(f"model id: {list(model_id_scene_info.keys())}")

    
    
    
    valid_timestamp_model = {}
    for view in static_views:
        timestamp = view.image_name
        valid_timestamp_model[timestamp] = []
        for model_id in model_id_scene_info.keys():
            if timestamp in model_id_scene_info[model_id].time_poses:
                
                valid_timestamp_model[timestamp].append(model_id)

    
    viewpoint_stack = []

    
    ema_loss_for_log = 0.0
    ema_depth_loss_for_log = 0.0
    ema_intensity_loss_for_log = 0.0
    ema_scale_for_log = 0.0
    ema_dp_for_log = 0.0
    ema_dgx_for_log = 0.0
    skipped_chamfer_views = 0

    
    progress_bar = tqdm(
        range(opt.iterations),
        leave=True,
        dynamic_ncols=True,
        desc="Training progress",
    )
    torch.cuda.synchronize();t0 = time.time()
    
    for iteration in range(1, opt.iterations + 1):
        
        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        
        if len(viewpoint_stack) == 0:
            
            viewpoint_stack = train_views.copy()

        
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))
        render_timestamp = viewpoint_cam.image_name

        
        world_to_camera_pose = np.eye(4)
        world_to_camera_pose[:3, :3] = np.transpose(viewpoint_cam.R)
        world_to_camera_pose[:3, 3] = viewpoint_cam.T
        camera_to_world_pose = np.linalg.inv(world_to_camera_pose)

        
        valid_model_info = []
        
        for model_id in valid_timestamp_model[render_timestamp]:
            time_pose = model_id_scene_info[model_id].time_poses[render_timestamp]
            model_to_camera_pose = time_pose.camera_pose   
            object_view = time_pose.view                   

            model_gaussian = model_id_scene_info[model_id].gaussians
            model_gaussian.update_learning_rate(iteration)

            
            
            
            model_to_world = camera_to_world_pose @ model_to_camera_pose

            valid_model_info.append(
                ValidModeInfo(
                    model_id=model_id,
                    model_pose=model_to_world,
                    model_view=object_view,
                    model_gaussians=model_gaussian,
                    need_train=True,
                )
            )

        
        if (iteration - 1) == debug_from:
            pipe.debug = True  

        retain_grad = (iteration < opt.update_until and iteration >= 0)

        render_pkg = renderComposite(
            viewpoint_cam,
            background,
            pipe,
            valid_model_info,
            dataset.max_depth,
            retain_grad=retain_grad,
            obj_type=gt_dynamic_model.obj_type,
            gt_dynamic_model=gt_dynamic_model
        )

        
        image = render_pkg["render"]              
        
        depth = render_pkg["depth"]               
        
        viewspace_point_tensor = render_pkg["viewspace_points"]
        
        visibility_filter = render_pkg["visibility_filter"]
        
        offset_selection_mask = render_pkg["selection_mask"]
        
        radii = render_pkg["radii"]
        
        scaling = render_pkg["scaling"]           
        
        opacity = render_pkg["neural_opacity"]
        
        points_with_model_id = render_pkg["points_with_model_id"]  
        
        visable_mask = render_pkg["visable_mask"]
        density_stats = render_pkg.get("density_stats", {})
        L_all_total = render_pkg["L_all_total"]
        
        gt_image = viewpoint_cam.original_image.cuda()   
        gt_objmask = viewpoint_cam.img_mask              

        ray_return = gt_image[0:1, ...]
        gt_ray_drop = 1.0 - ray_return
        gt_intensity = gt_image[1:2, ...] * ray_return * gt_objmask
        gt_depth = gt_image[2:3, ...] * ray_return * gt_objmask

        
        render_intensity = image[0:1, ...]
        rendered_depth = depth

        render_raydrop = image[1:2, ...].clamp(0.0, 1.0)
        render_intensity = render_intensity * ray_return * gt_objmask
        depth = depth * ray_return * gt_objmask
        raydrop_loss = torch.nn.functional.mse_loss(render_raydrop, gt_ray_drop)

        
        Ll1 = l1_loss(render_intensity, gt_intensity)
        
        depth_loss = l1_loss(depth, gt_depth)
        gt_point_mask = (ray_return > 0.5) & (gt_objmask > 0)
        predicted_point_mask = (render_raydrop < 0.5) & (gt_objmask > 0)
        chamfer_loss = range_view_chamfer_loss(
            rendered_depth,
            predicted_point_mask,
            gt_depth,
            gt_point_mask,
            viewpoint_cam.beam_inclinations,
        )
        if chamfer_loss is None:
            skipped_chamfer_views += 1
            if skipped_chamfer_views == 1:
                message = (
                    "A training view has an empty predicted or target point cloud. "
                    "Chamfer loss is skipped for views with an empty point cloud."
                )
                if logger is None:
                    print(f"[Warning] {message}")
                else:
                    logger.warning(message)
            chamfer_loss = rendered_depth.sum() * 0.0
        
        ssim_loss = (1.0 - ssim(render_intensity, gt_intensity))

        
        if scaling.shape[0] > 0:
            scaling_reg = 0.02 * scaling.prod(dim=1).mean()
        else:
            scaling_reg = scaling.new_zeros(())

        
        
        intensity_loss = ((1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * ssim_loss)
        STCR_loss = L_all_total

        loss = (
            depth_loss
            + opt.lambda_cd * chamfer_loss
            + scaling_reg
            + intensity_loss
            + raydrop_loss
            + STCR_loss
        )
        loss.backward()  

        
        with torch.no_grad():
            
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_dp_for_log = 0.4 * raydrop_loss.item() + 0.6 * ema_dp_for_log

            
            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "Loss": f"{ema_loss_for_log:.{7}f}",
                        "i_L": f"{intensity_loss.item():.{7}f}",
                        "d_L": f"{depth_loss.item():.{7}f}",
                        "dp_L": f"{ema_dp_for_log:.{7}f}",
                        "anchor": f"{len(model_id_scene_info[0].gaussians.get_anchor)}",
                    }
                )
                progress_bar.update(10)

            if iteration == opt.iterations:
                progress_bar.close()

            
            if iteration in testing_iterations:
                print("---------------------train----------------------")
                train_composite_report(
                    dataset,
                    iteration,
                    train_views,
                    model_id_scene_info,
                    valid_timestamp_model,
                    pipe,
                    background,
                    logger,
                    obj_type=gt_dynamic_model.obj_type,
                    gt_dynamic_model=gt_dynamic_model,
                )

                print("---------------------test----------------------")
                train_composite_report(
                    dataset,
                    iteration,
                    test_views,
                    model_id_scene_info,
                    valid_timestamp_model,
                    pipe,
                    background,
                    logger,
                    obj_type=gt_dynamic_model.obj_type,
                    gt_dynamic_model=gt_dynamic_model,
                )
                torch.cuda.synchronize();t1 = time.time()
                total_time = t1 - t0
                logger.info(
                    "[ITER %d] train_time=%.3f s",
                    iteration, total_time
                )

            
            for model_id, model_info in model_id_scene_info.items():
                densify_until_num_points = opt.densify_until_num_points
                model_scene = model_info.scene
                model_gaussian = model_info.gaussians

                
                if iteration in saving_iterations:
                    model_scene.save(iteration, model_id)

                    
                    if model_id == 0:
                        xyz_numpy = render_pkg["xyz"].detach().cpu().numpy()
                        opacity_numpy = render_pkg["opa"].detach().cpu().numpy()
                        out_save = np.concatenate((xyz_numpy, opacity_numpy), axis=1)
                        np.savetxt(
                            os.path.join(model_info.scene.model_path, "all_offset.txt"),
                            out_save,
                            fmt="%.4f",
                            comments="",
                        )


                
                if (
                    iteration < opt.update_until
                    and iteration > opt.start_stat
                    and model_gaussian.get_anchor.shape[0] < densify_until_num_points
                ):
                    
                    if model_id in valid_timestamp_model[render_timestamp]:
                        curr_viewspace_point_tensor_grad = viewspace_point_tensor.grad[
                            points_with_model_id == model_id
                        ]
                        curr_visibility_filter = visibility_filter[
                            points_with_model_id == model_id
                        ]

                        
                        model_gaussian.training_statis(
                            curr_viewspace_point_tensor_grad,
                            opacity[model_id],
                            curr_visibility_filter,
                            offset_selection_mask[model_id],
                            visable_mask[model_id],
                            density_stats.get(model_id),
                        )

                    
                    if (
                        iteration > opt.update_from
                        and iteration % opt.update_interval == 0
                    ):
                        densify_grad_threshold = opt.densify_grad_threshold
                        model_gaussian.adjust_anchor(
                            check_interval=opt.update_interval,
                            success_threshold=opt.success_threshold,
                            grad_threshold=densify_grad_threshold,
                            min_opacity=opt.min_opacity,
                        )

                
                elif iteration == opt.update_until:
                    del model_gaussian.opacity_accum
                    del model_gaussian.anchor_depth_accum
                    del model_gaussian.anchor_incidence_accum
                    del model_gaussian.anchor_incidence_demon
                    del model_gaussian.offset_gradient_accum
                    del model_gaussian.offset_denom
                    torch.cuda.empty_cache()

                
                if iteration < opt.iterations:
                    model_gaussian.optimizer.step() 
                    model_gaussian.optimizer.zero_grad(set_to_none=True) 

        
        torch.cuda.empty_cache()




    if logger is not None:
        logger.info(
            "Training views without a valid Chamfer pair: %d",
            skipped_chamfer_views,
        )
    elif skipped_chamfer_views:
        print(
            "Training views without a valid Chamfer pair:",
            skipped_chamfer_views,
        )









def train_composite_report(model_args, iteration, static_views,
                    model_id_scene_info, valid_timestamp_model, pipe, background, logger, obj_type=None,gt_dynamic_model=None):

    
    
    l1_test = 0.0
    psnr_test = 0.0

    
    in_mae = 0.0
    in_rmse = 0.0
    in_medae = 0.0
    in_ssim = 0.0

    
    ray_psnr = 0.0
    ray_ssim = 0.0
    ray_rmse = 0.0
    ray_mae = 0.0

    
    cd_test = 0.0
    fscore_test = 0.0
    rmse = 0.0
    mae = 0.0
    medae = 0.0

    

    total_number = len(static_views)
    if not total_number:
        return

    
    
    
    for idx, scene_view in enumerate(static_views):
        render_timestamp = scene_view.image_name  

        
        
        
        
        world_to_camera_pose = np.eye(4)
        world_to_camera_pose[:3, :3] = np.transpose(scene_view.R)  
        world_to_camera_pose[:3, 3] = scene_view.T                 
        camera_to_world_pose = np.linalg.inv(world_to_camera_pose) 

        
        
        
        
        valid_model_info = []
        for model_id in valid_timestamp_model[render_timestamp]:
            
            time_pose = model_id_scene_info[model_id].time_poses[render_timestamp]
            model_to_camera_pose = time_pose.camera_pose   
            object_view = time_pose.view                  

            
            model_gaussian = model_id_scene_info[model_id].gaussians
            model_gaussian.eval()

            
            
            model_to_world = camera_to_world_pose @ model_to_camera_pose

            
            valid_model_info.append(
                ValidModeInfo(
                    model_id=model_id,
                    model_pose=model_to_world,
                    model_view=object_view,
                    model_gaussians=model_gaussian,
                    need_train=False
                )
            )

        
        
        
        
        render_pkg = renderComposite(
            scene_view, background, pipe, valid_model_info,
            model_args.max_depth, retain_grad=False, obj_type=obj_type,gt_dynamic_model=gt_dynamic_model
        )
        image, depth = render_pkg["render"], render_pkg["depth"]

        
        
        
        
        
        
        
        
        render_intensity, depth, predicted_drop, gt_intensity, gt_depth, gt_drop = evaluate_range_view(
            image, depth, scene_view.original_image.cuda()
        )
        curr_ray_psnr, curr_ray_ssim, curr_ray_rmse, curr_ray_mae = range_image_metrics(
            predicted_drop, gt_drop
        )
        ray_psnr += curr_ray_psnr
        ray_ssim += curr_ray_ssim
        ray_rmse += curr_ray_rmse
        ray_mae += curr_ray_mae

        if iteration is not None:
            depth_numpy = depth.detach().cpu().numpy()
            intensity_numpy = render_intensity.detach().cpu().numpy()

            point_with_intensity = pano_to_lidar_with_intensities(
                depth_numpy[0, :, :],
                intensity_numpy[0],
                lidar_K=None,
                beam_inclinations=scene_view.beam_inclinations.detach().cpu().numpy()
            )

            gt_depth_numpy = gt_depth.detach().cpu().numpy()
            gt_intensity_numpy = gt_intensity.detach().cpu().numpy()
            gt_point_with_intensity = pano_to_lidar_with_intensities(
                gt_depth_numpy[0, :, :],
                gt_intensity_numpy[0],
                lidar_K=None,
                beam_inclinations=scene_view.beam_inclinations.detach().cpu().numpy()
            )

            
            save_path = os.path.join(
                model_id_scene_info[0].scene.model_path,
                f'render_point_{iteration}',
                str(model_args.block_id)
            )
            os.makedirs(save_path, exist_ok=True)

            
            header = "X Y Z Intensity\n"
            np.savetxt(
                os.path.join(save_path, str(render_timestamp) + "_render_points.txt"),
                point_with_intensity,
                fmt='%.4f',
                header=header,
                comments=''
            )
            np.savetxt(
                os.path.join(save_path, str(render_timestamp) + "_gt__points.txt"),
                gt_point_with_intensity,
                fmt='%.4f',
                header=header,
                comments=''
            )

        
        
        
        curr_psnr, curr_ssim, curr_rmse, curr_mae = range_image_metrics(render_intensity, gt_intensity)
        l1_test += curr_mae
        psnr_test += curr_psnr
        in_mae += curr_mae
        in_rmse += curr_rmse
        in_ssim += curr_ssim
        in_medae += (render_intensity - gt_intensity).abs().median().item()
        depth_error = depth - gt_depth
        mae += depth_error.abs().mean().item()
        rmse += depth_error.square().mean().sqrt().item()
        medae += depth_error.abs().median().item()

        points_meter = PointsMeter(
            scale=1, intrinsics=None, beam_inclinations=scene_view.beam_inclinations.detach().cpu().numpy()
        )
        points_meter.update(depth, gt_depth)
        cd, f_score = points_meter.measure()
        cd_test += cd
        fscore_test += f_score

    psnr_test /= total_number
    l1_test /= total_number

    in_ssim /= total_number
    in_mae /= total_number
    in_rmse /= total_number
    in_medae /= total_number

    cd_test /= total_number
    fscore_test /= total_number

    ray_psnr /= total_number
    ray_ssim /= total_number
    ray_rmse /= total_number
    ray_mae /= total_number

    mae /= total_number
    rmse /= total_number
    medae /= total_number

    
    
    
    logger.info(
        "\n[ITER {}] Evaluating: "
        "raydrop: PSNR {} SSIM {} RMSE {} MAE {} "
        "// intensity: L1 {} PSNR {} SSIM {} MAE {} RMSE {} MadAE {} "
        "// depth: CD {} Fscore {} MAE {} MedAE {} RMSE {}".format(
            iteration,
            ray_psnr, ray_ssim, ray_rmse, ray_mae,
            l1_test, psnr_test, in_ssim, in_mae, in_rmse, in_medae,
            cd_test, fscore_test, mae, medae, rmse
        )
    )

    
    
    
    torch.cuda.empty_cache()

    
    
    
    
    
    
    for model_id in valid_timestamp_model[render_timestamp]:
        model_gaussian = model_id_scene_info[model_id].gaussians
        model_gaussian.train()


def get_logger(path):
    import logging
    
    logger = logging.getLogger()
    
    logger.setLevel(logging.INFO)

    
    fileinfo = logging.FileHandler(os.path.join(path, "outputs.log"))
    fileinfo.setLevel(logging.INFO) 
    
    controlshow = logging.StreamHandler()
    controlshow.setLevel(logging.INFO)

    
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")

    
    fileinfo.setFormatter(formatter)
    controlshow.setFormatter(formatter)

    
    
    logger.addHandler(fileinfo)
    logger.addHandler(controlshow)

    return logger

if __name__ == "__main__":
    
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[3000,4000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[3000,4000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--gpu", type=str, default=None,
                        help="CUDA device index, or set CUDA_VISIBLE_DEVICES in the environment")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for Python, NumPy, PyTorch and CUDA")
    parser.add_argument("--train_block_id", type=int, default=None,
                        help="Optionally train only one partition block")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations = sorted(set(args.save_iterations + [args.iterations]))
    
    
    model_path = args.model_path
    os.makedirs(model_path, exist_ok=True)
    logger = get_logger(model_path)
    logger.info(f'args: {args}')
    logger.info("SourcePath " + args.source_path)
    logger.info("Optimizing " + args.model_path)

    if args.gpu is not None and args.gpu != '-1':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu) 
        logger.info(f'using GPU {args.gpu}') 

    
    
    
    
    
    safe_state(args.quiet, seed=args.seed)
    
    
    
    
    
    
    
    
    torch.autograd.set_detect_anomaly(args.detect_anomaly) 

    
    model_args = lp.extract(args)
    
    from scene.Waymo_Dynamic_dataloader import Waymo_Dataloader as GT_Dataloader

    
    
    
    
    block_info_with_extend, block_info_without_extend = dataPartition_50(model_args)

    for block_id, train_frame_times in block_info_with_extend.items():
        if args.train_block_id is not None and int(block_id) != args.train_block_id:
            continue
        logger.info(f'Training block_id: {block_id}')
        gt_dynamic_model = GT_Dataloader(model_args, train = True, train_frame_times=train_frame_times)
        model_args.block_id = block_id 
        training(
            gt_dynamic_model,
            model_args,
            op.extract(args),
            pp.extract(args),
            args.test_iterations,
            args.save_iterations,
            args.debug_from,
            logger,
        )
    
    
    logger.info("\nTraining complete.")
