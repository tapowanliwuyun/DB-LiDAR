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
import os
import torch
import numpy as np
from torchvision.utils import make_grid, save_image
from scene import Scene
import time
from gaussian_renderer import renderComposite
from tqdm import tqdm
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams
from scene.gaussian_model import GaussianModel
from utils.lidar_utils import PointsMeter, pano_to_lidar_with_intensities, evaluate_range_view, range_image_metrics
from scene.cameras import Camera
from utils.data_partition_utils import dataPartition_50

import matplotlib.pyplot as plt

cpu_count = os.cpu_count()
torch.set_num_threads(cpu_count)

from typing import NamedTuple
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

def make_render_subdir(dataset: ModelParams, iteration):
    """Generate the directory for a raw model render."""
    is_render_all_model = dataset.is_render_all_model
    version_tag = dataset.version_tag

    sub_dir = f"renders_{iteration}"
    if version_tag is not None:
        sub_dir = f"{sub_dir}_{version_tag}"

    if not is_render_all_model:
        sub_dir = f"{sub_dir}_{make_gt_subdir_end(dataset)}"

    return sub_dir

def make_gt_subdir(dataset: ModelParams):
    sub_dir_end = make_gt_subdir_end(dataset)
    sub_dir = "gt"
    if not dataset.is_render_all_model:
        sub_dir = f"{sub_dir}_{sub_dir_end}"
    return sub_dir


def make_gt_subdir_end(dataset: ModelParams, logger=None):
    is_render_all_model = dataset.is_render_all_model  
    is_render_only_background = dataset.is_render_only_background
    is_render_only_dynamic = dataset.is_render_only_dynamic
    if is_render_all_model:
        sub_dir_end = ""
    elif is_render_only_background:
        sub_dir_end = "background"
    elif is_render_only_dynamic:
        sub_dir_end = "dynamic"
    else:
        sub_dir_end = "other"
    return sub_dir_end


def render_set(gt_dynamic_model, dataset, name, iteration, valid_timestamp_model, model_id_scene_info, views, pipeline, background, logger=None):

    is_render_all_model = dataset.is_render_all_model
    is_render_only_background = dataset.is_render_only_background
    is_render_only_dynamic = dataset.is_render_only_dynamic

    sub_dir = make_render_subdir(dataset, iteration)

    render_path = os.path.join(dataset.model_path, sub_dir)

    gt_path = os.path.join(dataset.model_path, make_gt_subdir(dataset))
    render_2d_path = os.path.join(render_path, "2D")

    os.makedirs(render_path, exist_ok=True)
    os.makedirs(gt_path, exist_ok=True)
    os.makedirs(render_2d_path, exist_ok=True)

    t_list = []
    saved_ts = []
    warmup = 0  
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):

        render_timestamp = view.image_name
        world_to_camera_pose = np.eye(4)
        world_to_camera_pose[:3, :3] = np.transpose(view.R)
        world_to_camera_pose[:3, 3] = view.T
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

        torch.cuda.synchronize(); t0 = time.time()
        render_pkg = renderComposite(
            view,
            background,
            pipeline,
            valid_model_info,
            dataset.max_depth,
            retain_grad=False,
            obj_type=gt_dynamic_model.obj_type,
            is_render_all_model=is_render_all_model,
            is_render_only_background=is_render_only_background,
            is_render_only_dynamic=is_render_only_dynamic,
            gt_dynamic_model=gt_dynamic_model,
        )
        torch.cuda.synchronize(); t1 = time.time()
        
        t_list.append(t1-t0)

        rendering = render_pkg["render"]
        render_intensity = rendering[0:1,...]
        depth = render_pkg["depth"]

        gt = view.original_image.cuda()
        gt_ray_return_pano = gt[0:1, ...]
        gt_ray_drop_pano = 1.0 - gt_ray_return_pano
        gt_intensity_pano = gt[1:2, ...]
        gt_depth_pano = gt[2:3, ...]

        render_raydrop = rendering[1:2,...]
        render_raydrop = torch.clamp(render_raydrop, 0.0, 1.0)

        gt_intensity = (gt_intensity_pano * gt_ray_return_pano).detach().cpu().numpy()
        gt_depth = (gt_depth_pano * gt_ray_return_pano).detach().cpu().numpy()

        render_raydrop_mask = torch.where(render_raydrop < 0.5, 1, 0)
        render_intensity = render_intensity * render_raydrop_mask
        depth = depth * render_raydrop_mask

        vis_gt_raydrop = gt_ray_drop_pano.clamp(0, 1).repeat(3, 1, 1)
        vis_pred_raydrop = render_raydrop.clamp(0, 1).repeat(3, 1, 1)
        vis_gt_depth = visualize_depth(gt_depth_pano)
        vis_pred_depth = visualize_depth(depth)
        vis_gt_intensity = gt_intensity_pano.clamp(0, 1).repeat(3, 1, 1)
        vis_pred_intensity = render_intensity.clamp(0, 1).repeat(3, 1, 1)
        grid = [
            vis_gt_depth,
            vis_pred_depth,
            vis_gt_intensity,
            vis_pred_intensity,
            vis_gt_raydrop,
            vis_pred_raydrop,
        ]
        grid = make_grid(grid, nrow=1, padding=0)
        img_out_path = os.path.join(render_2d_path, f"{render_timestamp}.png")
        save_image(grid, img_out_path)


        depth_numpy = depth.detach().cpu().numpy()
        intensity_numpy = render_intensity.detach().cpu().numpy()
        depth_export_numpy = depth_numpy[0, :, :]
        intensity_export_numpy = intensity_numpy[0]
        beam_export_numpy = view.beam_inclinations.detach().cpu().numpy()

        point_with_intensity = pano_to_lidar_with_intensities(depth_export_numpy,intensity_export_numpy, lidar_K=None, beam_inclinations=beam_export_numpy)
        gt_point_with_intensity = pano_to_lidar_with_intensities(gt_depth[0, :, :],gt_intensity[0], lidar_K=None, beam_inclinations=view.beam_inclinations.detach().cpu().numpy())
        
        np.savetxt(os.path.join(render_path, "{}.txt".format(render_timestamp)), point_with_intensity)
        np.savetxt(os.path.join(gt_path, "{}.txt".format(render_timestamp)), gt_point_with_intensity)
        saved_ts.append(str(render_timestamp))

    logger.info("[%s] saved %d frames, timestamps: %s",
                name, len(saved_ts), ", ".join(saved_ts))

    
    
    
    t_eval = t_list[warmup:] if warmup < len(t_list) else []
    if len(t_eval) == 0:
        logger.info("[%-5s] timing: no valid frames (t_list=%d, warmup=%d)", name, len(t_list), warmup)
    else:
        total_time = float(np.sum(t_eval))
        avg_time = float(np.mean(t_eval))
        med_time = float(np.median(t_eval))
        p90_time = float(np.percentile(t_eval, 90))
        min_time = float(np.min(t_eval))
        max_time = float(np.max(t_eval))

        fps = (len(t_eval) / total_time) if total_time > 0 else float("inf")

        logger.info(
            "[%-5s] timing summary: frames=%d (warmup=%d excluded) | "
            "avg=%.3f ms med=%.3f ms p90=%.3f ms | min=%.3f ms max=%.3f ms | "
            "FPS=%.2f | total=%.3f s",
            name, len(t_eval), warmup,
            avg_time * 1000.0, med_time * 1000.0, p90_time * 1000.0,
            min_time * 1000.0, max_time * 1000.0,
            fps, total_time
        )



def disturbTranslation(lidar_to_world, diff_lidar_xyz):
    if diff_lidar_xyz is None:
        return lidar_to_world
    lidar_to_world_rotation = lidar_to_world[:3, :3]
    curr_trans = lidar_to_world_rotation.dot(np.transpose(diff_lidar_xyz))
    lidar_to_world[:3, 3] += np.squeeze(curr_trans)
    return lidar_to_world


def visualize_depth(depth, near=2, far=50, linear=False, scale_factor=None):
    if scale_factor is not None:
        depth = depth / scale_factor

    depth = depth[0].clone().detach().cpu().numpy()
    colormap = plt.get_cmap('turbo')
    curve_fn = lambda x: -np.log(x + np.finfo(np.float32).eps)
    if linear:
        curve_fn = lambda x: -x
    eps = np.finfo(np.float32).eps
    near = near if near else depth.min()
    far = far if far else depth.max()
    near -= eps
    far += eps
    near, far, depth = [curve_fn(x) for x in [near, far, depth]]
    depth = np.nan_to_num(
        np.clip((depth - np.minimum(near, far)) / np.abs(far - near), 0, 1))
    vis = colormap(depth)[:, :, :3]
    out_depth = np.clip(np.nan_to_num(vis), 0., 1.) * 255
    out_depth = torch.from_numpy(out_depth).permute(2, 0, 1).float().cuda() / 255
    return out_depth

    
     
def render_sets(gt_dynamic_model, dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, logger=None):

    model_id_list = [0]
    if gt_dynamic_model.get_dynamic_obj_id_list() is not None:
        model_id_list.extend(gt_dynamic_model.get_dynamic_obj_id_list())
    print("model_id_list ", model_id_list)

    with torch.no_grad():
        static_views = None
        model_id_scene_info = {}

        for model_id in model_id_list:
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
                load_iteration=iteration,
            )
            
            if model_scene.init_status:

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
                    time_poses[timestamp] = TimePose(camera_pose=camera_pose, view=view, valid_mask=view.img_mask, gt_mask=view.original_image)

                model_id_scene_info[model_id] = GaussianView(gaussians=model_gaussians, scene=model_scene, time_poses=time_poses) 
                
            model_gaussians.eval()
        train_views = []
        test_views = []
        for scene_view in static_views:
            if gt_dynamic_model.global_frame_indices[scene_view.uid] % 10 == 9:
                test_views.append(scene_view)
            else:
                train_views.append(scene_view)

        logger.info(f"！！！！！！！！！！！！！block id: {dataset.block_id}！！！！！！！！！！！！！")
        logger.info(f"！！！！！！！！！！！！！iteration: {iteration}！！！！！！！！！！！！！")
        logger.info(f"model id: {list(model_id_scene_info.keys())}")

        
        valid_timestamp_model = {}
        for view in static_views:
            timestamp = view.image_name
            valid_timestamp_model[timestamp] = []
            for model_id in model_id_scene_info.keys():
                if timestamp in model_id_scene_info[model_id].time_poses:
                    valid_timestamp_model[timestamp].append(model_id)  



        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        if not os.path.exists(dataset.model_path):
            os.makedirs(dataset.model_path)

        if not skip_train:
            logger.info("--------------------Train render start --------------------")
            render_set(
                gt_dynamic_model,
                dataset,
                "train",
                iteration,
                valid_timestamp_model,
                model_id_scene_info,
                train_views,
                pipeline,
                background,
                logger=logger,
            )
            train_composite_report(
                dataset,
                iteration,
                train_views,
                model_id_scene_info,
                valid_timestamp_model,
                pipeline,
                background,
                logger=logger,
                obj_type=gt_dynamic_model.obj_type,
                gt_dynamic_model=gt_dynamic_model,
            )
            logger.info("--------------------Train render end --------------------")

        if not skip_test:
            logger.info("--------------------Test render start --------------------")
            render_set(
                gt_dynamic_model,
                dataset,
                "test",
                iteration,
                valid_timestamp_model,
                model_id_scene_info,
                test_views,
                pipeline,
                background,
                logger=logger,
            )
            train_composite_report(
                dataset,
                iteration,
                test_views,
                model_id_scene_info,
                valid_timestamp_model,
                pipeline,
                background,
                logger=logger,
                obj_type=gt_dynamic_model.obj_type,
                gt_dynamic_model=gt_dynamic_model,
            )
            logger.info("--------------------Test render end --------------------")

def get_logger(path, sub_dir:str="metric.log"):
    import logging
    
    logger = logging.getLogger()
    
    logger.setLevel(logging.INFO)

    
    fileinfo = logging.FileHandler(os.path.join(path, sub_dir))
    fileinfo.setLevel(logging.INFO) 
    
    controlshow = logging.StreamHandler()
    controlshow.setLevel(logging.INFO)

    
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")

    
    fileinfo.setFormatter(formatter)
    controlshow.setFormatter(formatter)

    
    
    logger.addHandler(fileinfo)
    logger.addHandler(controlshow)

    return logger

def train_composite_report(model_args, iteration, static_views,
                    model_id_scene_info, valid_timestamp_model, pipe, background, logger=None, obj_type=None,gt_dynamic_model=None):

    is_render_all_model = model_args.is_render_all_model  
    is_render_only_background = model_args.is_render_only_background
    is_render_only_dynamic = model_args.is_render_only_dynamic

    
    
    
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
    if not is_render_all_model or np.any(getattr(gt_dynamic_model, "diff_lidar_xyz", None)):
        if logger is not None:
            logger.info("Composite metrics require a complete scene at the observed sensor pose.")
        return

    
    
    
    for idx, scene_view in enumerate(
            tqdm(static_views, total=len(static_views), desc="Evaluating", dynamic_ncols=True)):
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
            model_args.max_depth, retain_grad=False, obj_type=obj_type,is_render_all_model=is_render_all_model,is_render_only_background= is_render_only_background,is_render_only_dynamic =is_render_only_dynamic,gt_dynamic_model=gt_dynamic_model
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

    ray_psnr /= total_number
    ray_ssim /= total_number
    ray_rmse /= total_number
    ray_mae /= total_number

    cd_test /= total_number
    fscore_test /= total_number

    mae /= total_number
    rmse /= total_number
    medae /= total_number

    
    
    
    if logger!=None:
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
    else:
        print(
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




def main():
    parser = ArgumentParser(description="Render DB-LiDAR checkpoints")
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iterations", nargs="+", type=int, default=[4000])
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--diff_lidar_xyz",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 0.0],
        metavar=("X", "Y", "Z"),
    )
    args = parser.parse_args()
    if not args.source_path or not args.model_path:
        parser.error("--source_path and --model_path are required")

    os.makedirs(args.model_path, exist_ok=True)
    safe_state(args.quiet)
    args.diff_lidar_xyz = np.asarray(args.diff_lidar_xyz, dtype=np.float32)
    if args.version_tag is None:
        args.version_tag = "dlxyz_" + "_".join(
            f"{coordinate:g}" for coordinate in args.diff_lidar_xyz
        )
    model_args = model.extract(args)
    _, block_info_without_extend = dataPartition_50(model_args)

    logger = get_logger(args.model_path, sub_dir="render.log")
    logger.info("Rendering %s", args.model_path)
    from scene.Waymo_Dynamic_dataloader import Waymo_Dataloader

    for block_id, frame_times in block_info_without_extend.items():
        logger.info("Rendering block %s", block_id)
        dynamic_model = Waymo_Dataloader(
            model_args,
            train=False,
            train_frame_times=frame_times,
            diff_lidar_xyz=args.diff_lidar_xyz,
        )
        model_args.block_id = block_id
        for iteration in args.iterations:
            render_sets(
                dynamic_model,
                model_args,
                iteration,
                pipeline.extract(args),
                args.skip_train,
                args.skip_test,
                logger=logger,
            )
    logger.info("Rendering and evaluation complete.")


if __name__ == "__main__":
    main()
