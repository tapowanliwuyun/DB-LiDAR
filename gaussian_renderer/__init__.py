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
import torch
from einops import repeat
from scipy.spatial.transform import Rotation

import math
from scipy.spatial import cKDTree
from scene.gaussian_model import GaussianModel
from diff_lidargs_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from extern.chamfer3D.dist_chamfer_3D import chamfer_3DDist
import torch.nn.functional as F

_chamfer_distance = chamfer_3DDist()


def _empty_lidar_render(viewpoint_camera, background):
    height = int(viewpoint_camera.image_height)
    width = int(viewpoint_camera.image_width)
    intensity = background[0].expand(height, width)
    ray_drop = torch.ones_like(intensity)
    rendered_image = torch.stack((intensity, ray_drop), dim=0)
    empty_map = rendered_image.new_zeros((1, height, width))
    return rendered_image, empty_map, empty_map


def build_time_pe(frame_id_tensor: torch.Tensor,
                  max_frame_num: int,
                  num_frequencies: int = 4) -> torch.Tensor:

    denom = max(max_frame_num - 1, 1)
    t_norm = (frame_id_tensor.float() / float(denom)).clamp(0.0, 1.0)
    t_norm = t_norm.view(-1, 1)                       

    device = t_norm.device

    
    
    freqs = (2.0 ** torch.arange(num_frequencies, device=device)).float() * math.pi   

    
    angles = t_norm * freqs.view(1, -1)              

    
    t_pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    return t_pe

def chamfer_distance_simple(x, y):
    """
    x: [N, 3]
    y: [M, 3]
    """
    if x.numel() == 0 or y.numel() == 0:
        return x.new_tensor(0.0)

    if x.is_cuda and y.is_cuda:
        distances_xy, distances_yx, _, _ = _chamfer_distance(
            x.unsqueeze(0).contiguous(), y.unsqueeze(0).contiguous()
        )
        return distances_xy.mean() + distances_yx.mean()

    distances = torch.cdist(x, y, p=2).square()
    return distances.min(dim=1).values.mean() + distances.min(dim=0).values.mean()


def aggregate_anchor_values(anchor_indices, values, num_anchors):
    """
    Aggregate per-offset values back to visible anchors with a simple mean.

    Args:
        anchor_indices: [M] anchor index for each selected offset.
        values:         [M, 1] per-offset values.
        num_anchors:    number of visible anchors.
        Returns per-anchor means and a mask indicating anchors with observations.
    """
    if num_anchors == 0:
        empty = values.new_zeros((0, 1))
        return empty, empty.bool()

    anchor_indices = anchor_indices.reshape(-1).long()
    values = values.reshape(-1, 1)

    aggregated = values.new_zeros((num_anchors, 1))
    if anchor_indices.numel() == 0 or values.numel() == 0:
        return aggregated, torch.zeros_like(aggregated, dtype=torch.bool)

    value_sum = values.new_zeros((num_anchors, 1))
    value_count = values.new_zeros((num_anchors, 1))
    value_sum.index_add_(0, anchor_indices, values)
    value_count.index_add_(0, anchor_indices, torch.ones_like(values))

    valid_mask = value_count > 0
    aggregated[valid_mask] = value_sum[valid_mask] / value_count[valid_mask]
    return aggregated, valid_mask


def get_knn_indices(points, neighbor_count=8):
    if points.shape[0] < 2:
        return torch.empty((points.shape[0], 0), dtype=torch.long, device=points.device)

    point_array = points.detach().float().cpu().numpy()
    neighbor_count = min(neighbor_count, point_array.shape[0] - 1)
    query_count = min(neighbor_count + 1, point_array.shape[0])
    _, queried_indices = cKDTree(point_array).query(point_array, k=query_count)
    if queried_indices.ndim == 1:
        queried_indices = queried_indices[:, None]

    neighbors = np.empty((point_array.shape[0], neighbor_count), dtype=np.int64)
    for point_index, candidates in enumerate(queried_indices):
        candidates = candidates[candidates != point_index]
        neighbors[point_index] = candidates[:neighbor_count]

    return torch.as_tensor(neighbors, dtype=torch.long, device=points.device)


def local_covariance_normals(points, neighbor_indices):
    if neighbor_indices.shape[1] < 3:
        normals = points.new_zeros((neighbor_indices.shape[0], 3))
        valid = torch.zeros(
            neighbor_indices.shape[0], dtype=torch.bool, device=points.device
        )
        return normals, valid

    neighbors = points[neighbor_indices]
    centered = neighbors - neighbors.mean(dim=1, keepdim=True)
    covariance = centered.transpose(1, 2) @ centered
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance.detach())
    normals = F.normalize(eigenvectors[:, :, 0], dim=-1, eps=1e-6)
    valid = (
        torch.isfinite(eigenvalues).all(dim=1)
        & (eigenvalues[:, 2] > 0)
        & (eigenvalues[:, 1] > eigenvalues[:, 2] * 1e-6)
    )
    return normals, valid

def generate_neural_gaussians(viewpoint_camera, pc: GaussianModel, visible_mask=None, is_training=False,
                              is_trick=False, frame_id = 0, model_id = 0, model_type = None,
                              gt_dynamic_model = None, max_depth=80.0, frame_count=50):
    
    if visible_mask is None:
        
        visible_mask = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device=pc.get_anchor.device)

    feat = pc._anchor_feat[visible_mask]  
    anchor = pc.get_anchor[visible_mask]  
    grid_offsets = pc._offset[visible_mask]  
    grid_scaling = pc.get_scaling[visible_mask]  

    if anchor.shape[0] == 0:
        zero_dependency = pc._anchor.sum() * 0.0
        empty_xyz = anchor.new_empty((0, 3)) + zero_dependency
        empty_color = anchor.new_empty((0, pc.color_channel)) + zero_dependency
        empty_opacity = anchor.new_empty((0, 1)) + zero_dependency
        empty_scaling = anchor.new_empty((0, 2)) + zero_dependency
        empty_rotation = anchor.new_empty((0, 4)) + zero_dependency
        empty_neural_opacity = anchor.new_empty((0, 1)) + zero_dependency
        empty_mask = torch.empty((0,), dtype=torch.bool, device=anchor.device)
        if is_training:
            density_stats = {
                "anchor_depth": anchor.new_empty((0, 1)),
                "anchor_incidence": anchor.new_empty((0, 1)),
                "anchor_incidence_valid": torch.empty(
                    (0, 1), dtype=torch.bool, device=anchor.device
                ),
            }
            return (
                empty_xyz,
                empty_color,
                empty_opacity,
                empty_scaling,
                empty_rotation,
                empty_neural_opacity,
                empty_mask,
                zero_dependency,
                density_stats,
            )
        return (
            empty_xyz,
            empty_color,
            empty_opacity,
            empty_scaling,
            empty_rotation,
        )

    
    if is_trick:
        
        ob_view = anchor - viewpoint_camera.lidar_center
        
    else:
        
        ob_view = anchor - viewpoint_camera.camera_center  

    
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    
    ob_view = ob_view / ob_dist.clamp_min(1e-6)

    
    cat_local_view = torch.cat([feat, ob_view, ob_dist], dim=1)  
    neural_opacity = pc.get_opacity_mlp(cat_local_view)

    neural_opacity = neural_opacity.reshape([-1, 1])
    mask = (neural_opacity > 0.0).view(-1)
    visible_anchor_depth = ob_dist.detach().reshape(-1, 1)
    selected_anchor_indices = torch.arange(
        anchor.shape[0], device=anchor.device
    ).repeat_interleave(pc.n_offsets)[mask]
    opacity = neural_opacity[mask]

    scale_rot = pc.get_cov_mlp(cat_local_view)
    
    scale_rot = scale_rot.reshape([anchor.shape[0] * pc.n_offsets, 6])  

    local_gaussian_positions = (
        anchor.unsqueeze(1) + grid_offsets * grid_scaling[:, :3].unsqueeze(1)
    ).reshape(-1, 3)
    normalized_model_type = str(model_type).upper()
    is_dynamic_pedestrian = model_id != 0 and (
        "PEDESTRIAN" in normalized_model_type
    )
    repeated_features = repeat(feat, "n (c) -> (n k) c", k=pc.n_offsets)
    if is_dynamic_pedestrian:
        frame_id_tensor = torch.full(
            (feat.shape[0], 1),
            frame_id,
            dtype=feat.dtype,
            device=feat.device,
        )
        t_pe = build_time_pe(frame_id_tensor, frame_count, num_frequencies=4)
        repeated_instance_embedding = repeat(
            pc._instance_embedding.unsqueeze(0).expand_as(feat),
            "n (c) -> (n k) c",
            k=pc.n_offsets,
        )
        repeated_time = repeat(t_pe, "n c -> (n k) c", k=pc.n_offsets)
        dynamic_inputs = torch.cat(
            [repeated_features, local_gaussian_positions, repeated_time,
             repeated_instance_embedding],
            dim=1,
        )
        dynamic_delta_x = pc.get_dynamic_delat_x_mlp(dynamic_inputs).view(-1, 3)
    else:
        dynamic_delta_x = local_gaussian_positions.new_zeros(
            (local_gaussian_positions.shape[0], 3)
        )

    L_total = dynamic_delta_x.new_tensor(0.0)
    if is_dynamic_pedestrian and is_training and torch.is_grad_enabled():
        all_anchor = pc.get_anchor
        all_offsets = pc._offset
        all_scaling = pc.get_scaling
        all_features = pc._anchor_feat
        all_positions = (
            all_anchor.unsqueeze(1)
            + all_offsets * all_scaling[:, :3].unsqueeze(1)
        ).reshape(-1, 3)
        all_repeated_features = repeat(
            all_features, "n (c) -> (n k) c", k=pc.n_offsets
        )
        all_instance_embedding = repeat(
            pc._instance_embedding.unsqueeze(0).expand_as(all_features),
            "n (c) -> (n k) c",
            k=pc.n_offsets,
        )
        all_frame_ids = torch.full(
            (all_features.shape[0], 1),
            frame_id,
            dtype=all_features.dtype,
            device=all_features.device,
        )
        all_current_time = build_time_pe(all_frame_ids, frame_count, 4)
        all_previous_time = build_time_pe(
            torch.full_like(all_frame_ids, frame_id - 1), frame_count, 4
        )
        def predict_deformation(time_encoding):
            deformation_input = torch.cat(
                [
                    all_repeated_features,
                    all_positions,
                    repeat(time_encoding, "n c -> (n k) c", k=pc.n_offsets),
                    all_instance_embedding,
                ],
                dim=1,
            )
            return pc.get_dynamic_delat_x_mlp(deformation_input).view(-1, 3)

        all_current_deformation = predict_deformation(all_current_time)
        all_previous_deformation = predict_deformation(all_previous_time)
        has_previous_observation = frame_id > 0
        if gt_dynamic_model is not None and model_id != 0:
            object_frame_indices = gt_dynamic_model.get_obj_global_frame_indices(
                model_id
            )
            if object_frame_indices:
                first_object_frame = min(object_frame_indices)
                has_previous_observation = frame_id > first_object_frame

        if has_previous_observation:
            L_temp = (
                (all_current_deformation - all_previous_deformation)
                .square()
                .sum(dim=1)
                .mean()
            )
        else:
            L_temp = all_current_deformation.new_tensor(0.0)
        spatial_knn_indices = get_knn_indices(all_positions, neighbor_count=8)
        if spatial_knn_indices.shape[1] > 0:
            neighbor_deformations = all_current_deformation[spatial_knn_indices]
            L_spat = (
                (all_current_deformation[:, None, :] - neighbor_deformations)
                .square()
                .sum(dim=-1)
                .sum(dim=1)
                .mean()
            )
        else:
            L_spat = all_current_deformation.new_tensor(0.0)

        reference_points = None
        if gt_dynamic_model is not None:
            reference_points = gt_dynamic_model.get_obj_reference_pcd(model_id)
        if reference_points is None or len(reference_points) == 0:
            raise ValueError(
                f"Pedestrian instance {model_id} requires an observed initial-frame "
                "point cloud for STCR consistency supervision."
            )
        if (
            getattr(pc, "_consistency_reference_model_id", None) != model_id
            or getattr(pc, "_consistency_reference_points", None) is None
        ):
            pc._consistency_reference_points = torch.as_tensor(
                reference_points,
                dtype=local_gaussian_positions.dtype,
                device=local_gaussian_positions.device,
            )
            pc._consistency_reference_model_id = model_id
        L_mfgc = chamfer_distance_simple(
            all_positions + all_current_deformation,
            pc._consistency_reference_points,
        )
        L_total = 0.01 * L_temp + 0.01 * L_spat + 0.05 * L_mfgc

    
    
    concatenated = torch.cat([grid_scaling, anchor], dim=-1)
    concatenated_repeated = repeat(concatenated, "n (c) -> (n k) c", k=pc.n_offsets)
    repeated_grid_scale = repeat(grid_scaling[:, :3], "n c -> (n k) c", k=pc.n_offsets)
    repeated_grid_shape = repeat(grid_scaling[:, 3:], "n c -> (n k) c", k=pc.n_offsets)
    repeated_anchor = repeat(anchor, "n c -> (n k) c", k=pc.n_offsets)
    offsets = grid_offsets.reshape(-1, 3)
    offsets_scaled = offsets * repeated_grid_scale
    xyz_all = repeated_anchor + offsets_scaled
    if is_dynamic_pedestrian:
        xyz_all = xyz_all + dynamic_delta_x

    if is_trick:
        lidar_center = viewpoint_camera.lidar_center
    else:
        lidar_center = viewpoint_camera.camera_center
    lidar_center = lidar_center.reshape(-1)
    gaussian_view_direction = F.normalize(xyz_all - lidar_center[None, :], dim=-1, eps=1e-6)
    scene_inputs = torch.cat([repeated_features, gaussian_view_direction], dim=1)
    intensity_scene_response = pc.get_intensity_scene_response_mlp(scene_inputs)
    raydrop_scene_response = pc.get_raydrop_scene_response_mlp(scene_inputs)

    anchor_incidence_stats = torch.ones(
        (anchor.shape[0], 1), device=anchor.device, dtype=anchor.dtype
    )
    anchor_incidence_valid = torch.ones_like(anchor_incidence_stats, dtype=torch.bool)
    with torch.no_grad():
        if xyz_all.shape[0] > 0:
            gaussian_knn_indices = get_knn_indices(xyz_all, neighbor_count=8)
            gaussian_normal, valid_gaussian_normals = local_covariance_normals(
                xyz_all, gaussian_knn_indices
            )
            view_dir_to_lidar = F.normalize(lidar_center[None, :] - xyz_all, dim=-1, eps=1e-6)
            cos_incidence = (
                (gaussian_normal * view_dir_to_lidar)
                .sum(dim=-1, keepdim=True)
                .abs()
                .clamp(0.0, 1.0)
            )
            cos_incidence = torch.where(
                valid_gaussian_normals[:, None],
                cos_incidence,
                torch.zeros_like(cos_incidence),
            )
        else:
            cos_incidence = xyz_all.new_empty((0, 1))
            valid_gaussian_normals = torch.zeros(
                (0,), dtype=torch.bool, device=xyz_all.device
            )
        selected_incidence_valid = valid_gaussian_normals[mask]
        anchor_incidence_stats, anchor_incidence_valid = aggregate_anchor_values(
            selected_anchor_indices[selected_incidence_valid],
            cos_incidence[mask][selected_incidence_valid].detach(),
            anchor.shape[0],
        )

    lidar_center_view = lidar_center.reshape(1, 3)
    normalized_range = (
        torch.linalg.vector_norm(xyz_all - lidar_center_view, dim=-1, keepdim=True)
        / max(float(max_depth), 1.0)
    ).clamp(0.0, 1.0)
    measurement_inputs = torch.cat(
        [normalized_range.detach(), cos_incidence.detach()], dim=1
    )
    intensity_measurement = pc.get_intensity_measurement_mlp(measurement_inputs)
    raydrop_measurement = pc.get_raydrop_measurement_mlp(measurement_inputs)
    intensity = F.softplus(
        intensity_scene_response + intensity_measurement + pc._db_ngr_bias[0]
    )
    raydrop = torch.sigmoid(
        raydrop_scene_response + raydrop_measurement + pc._db_ngr_bias[1]
    )

    color = torch.cat([intensity, raydrop], dim=1).contiguous()
    concatenated_all = torch.cat(
        [concatenated_repeated, color, scale_rot, offsets, dynamic_delta_x], dim=-1
    )
    masked = concatenated_all[mask]
    scaling_repeat, repeat_anchor, color, scale_rot, offsets, dynamic_delta_x = masked.split(
        [5, 3, pc.color_channel, 6, 3, 3], dim=-1
    )
    scaling = scaling_repeat[:, 3:] * torch.sigmoid(scale_rot[:, :2])
    rot = pc.rotation_activation(scale_rot[:, 2:6])
    offsets = offsets * scaling_repeat[:, :3]
    xyz = repeat_anchor + offsets
    if is_dynamic_pedestrian:
        xyz = xyz + dynamic_delta_x

    if is_training:
        density_stats = {
            "anchor_depth": visible_anchor_depth,
            "anchor_incidence": anchor_incidence_stats,
            "anchor_incidence_valid": anchor_incidence_valid,
        }
        return xyz, color, opacity, scaling, rot, neural_opacity, mask, L_total, density_stats
    return xyz, color, opacity, scaling, rot


def renderComposite(viewpoint_cam, background, pipe, valid_model_info, max_depth, retain_grad=True, obj_type = None, is_render_all_model=True,is_render_only_background=False,is_render_only_dynamic=False,gt_dynamic_model=None):

    is_render_all_model = is_render_all_model  
    is_render_only_background = is_render_only_background
    is_render_only_dynamic = is_render_only_dynamic

    
    total_opacity_dict = {}
    total_mask_dict = {}
    total_visable_dict = {}
    total_density_stats = {}

    
    total_xyz = None
    total_color = None
    total_opacity = None
    total_scaling = None
    total_rot = None
    total_points_with_model_id = None
    total_screenspace_points = None

    
    init = False  
    L_all_total = 0.0
    
    for model_info in valid_model_info:

        if is_render_all_model == False:
            if is_render_only_background:
                if model_info.model_id != 0: 
                    continue
            elif is_render_only_dynamic:
                if model_info.model_id == 0: 
                    continue
                

        
        data_type = model_info.model_gaussians.get_anchor.dtype

        
        model_visible_mask = prefilter_voxel(
            model_info.model_view,
            model_info.model_gaussians,
            pipe,
            background,
            max_depth
        )


        
        
        timestamp = str(viewpoint_cam.image_name)
        if gt_dynamic_model is not None:
            local_frame_id = int(gt_dynamic_model.timestep_2_frameid[timestamp])
            frame_id = int(gt_dynamic_model.global_frame_indices[local_frame_id])
            frame_count = len(gt_dynamic_model.frames_data)
        else:
            frame_id = int(timestamp)
            frame_count = max(frame_id + 1, 2)
        mid = model_info.model_id
        if obj_type is None:
            obj_type = {}
        model_type = obj_type.get(mid,obj_type.get(str(mid),None))
        model_xyz, model_color, model_opacity, model_scaling, model_rot, neural_opacity, mask, L_total, density_stats = (
            generate_neural_gaussians(
                model_info.model_view,
                model_info.model_gaussians,
                model_visible_mask,
                True,
                is_trick=not init,
                frame_id=frame_id,
                model_id=model_info.model_id,
                model_type=model_type,
                gt_dynamic_model=gt_dynamic_model,
                max_depth=max_depth,
                frame_count=frame_count,
            )
        )
        L_all_total += L_total

        
        total_opacity_dict[model_info.model_id] = neural_opacity
        total_mask_dict[model_info.model_id] = mask
        total_visable_dict[model_info.model_id] = model_visible_mask
        total_density_stats[model_info.model_id] = {
            "anchor_depth": torch.clamp(
                density_stats["anchor_depth"] / max(float(max_depth), 1.0),
                min=0.0,
                max=1.0,
            ).detach(),
            "anchor_incidence": density_stats["anchor_incidence"].clamp(0.0, 1.0).detach(),
            "anchor_incidence_valid": density_stats["anchor_incidence_valid"].detach(),
        }

        
        curr_screenspace_points = torch.zeros((model_xyz.shape[0], 4), dtype=data_type, requires_grad=retain_grad,
                                              device="cuda")
        
        curr_points_with_model_id = torch.full((model_xyz.shape[0],), model_info.model_id)

        
        
        model_to_world_r = (
            torch.from_numpy(model_info.model_pose[:3, :3]).cuda().to(torch.float32)
        )
        model_to_world_t = (
            torch.from_numpy(model_info.model_pose[:3, 3]).cuda().to(torch.float32)
        )
        
        model_to_world_q = Rotation.from_matrix(
            torch.from_numpy(model_info.model_pose[:3, :3])
        ).as_quat()  
        w1 = model_to_world_q[3]
        x1 = model_to_world_q[0]
        y1 = model_to_world_q[1]
        z1 = model_to_world_q[2]

        
        w2 = model_rot[:, 0]
        x2 = model_rot[:, 1]
        y2 = model_rot[:, 2]
        z2 = model_rot[:, 3]

        
        model_rot[:, 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        model_rot[:, 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        model_rot[:, 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        model_rot[:, 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

        
        model_xyz = model_to_world_r @ model_xyz.t() + model_to_world_t.reshape(3, 1)

        
        if not init:
            
            total_xyz = model_xyz.t()
            total_color = model_color
            total_opacity = model_opacity
            total_scaling = model_scaling
            total_rot = model_rot
            total_screenspace_points = curr_screenspace_points
            total_points_with_model_id = curr_points_with_model_id
            init = True
        else:
            
            total_xyz = torch.cat((total_xyz, model_xyz.t()), dim=0)
            total_color = torch.cat((total_color, model_color), dim=0)
            total_opacity = torch.cat((total_opacity, model_opacity), dim=0)
            total_scaling = torch.cat((total_scaling, model_scaling), dim=0)
            total_rot = torch.cat((total_rot, model_rot), dim=0)
            total_screenspace_points = torch.cat((total_screenspace_points, curr_screenspace_points), dim=0)
            total_points_with_model_id = torch.cat((total_points_with_model_id, curr_points_with_model_id), dim=0)

    
    if total_xyz is None or total_xyz.shape[0] == 0:
        rendered_image, depth, occ = _empty_lidar_render(
            viewpoint_cam, background
        )
        if total_color is not None:
            zero_dependency = total_color.sum() * 0.0
            rendered_image = rendered_image + zero_dependency
            depth = depth + zero_dependency
        empty_points = background.new_empty((0, 3))
        empty_scaling = background.new_empty((0, 2))
        empty_opacity = background.new_empty((0, 1))
        empty_rot = background.new_empty((0, 4))
        empty_screenspace = background.new_empty((0, 4))
        empty_radii = background.new_empty((0,))
        return {
            "render": rendered_image,
            "depth": depth,
            "occ": occ,
            "mid_depth_diff": occ,
            "viewspace_points": empty_screenspace,
            "visibility_filter": empty_radii.bool(),
            "radii": empty_radii,
            "points_with_model_id": torch.empty(
                (0,), dtype=torch.long, device=background.device
            ),
            "selection_mask": total_mask_dict,
            "visable_mask": total_visable_dict,
            "density_stats": total_density_stats,
            "neural_opacity": total_opacity_dict,
            "scaling": empty_scaling,
            "xyz": empty_points,
            "opa": empty_opacity,
            "L_all_total": L_all_total,
        }

    if retain_grad and total_screenspace_points.numel() > 0:
        total_screenspace_points.retain_grad()

    
    raster_background = background.clone()
    raster_background[1] = 1.0
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_cam.image_height),
        image_width=int(viewpoint_cam.image_width),
        bg=raster_background,
        scale_modifier=1.0,
        depth_threshold=0.001,
        viewmatrix=viewpoint_cam.world_view_transform,
        projmatrix=viewpoint_cam.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_cam.lidar_center,
        prefiltered=False,
        beam_inclinations=viewpoint_cam.beam_inclinations,  
        debug=pipe.debug,
        lidar_far=int(max_depth),
        lidar_near=int(0)
    )

    
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    
    
    
    
    
    
    rendered_image, radii, allmap, pixels = rasterizer(
        means3D=total_xyz,
        means2D=total_screenspace_points,
        shs=None,
        colors_precomp=total_color,
        opacities=total_opacity,
        scales=total_scaling,
        rotations=total_rot,
        cov3D_precomp=None)

    
    depth = allmap[0:1]

    
    
    

    
    occ = allmap[1:2]
    
    mid_depth_diff = torch.abs(allmap[5:6] - allmap[0:1])

    
    return {"render": rendered_image,
            "depth": depth,
            "occ": occ,
            "mid_depth_diff": mid_depth_diff,
            "viewspace_points": total_screenspace_points,
            "visibility_filter": radii > 0,
            "radii": radii,
            "points_with_model_id": total_points_with_model_id,
            "selection_mask": total_mask_dict,
            "visable_mask": total_visable_dict,
            "density_stats": total_density_stats,
            "neural_opacity": total_opacity_dict,
            "scaling": total_scaling,
            "xyz": total_xyz,
            "opa": total_opacity,
            "L_all_total": L_all_total
            }


def render(viewpoint_cam, background, pipe, gs, max_depth, retain_grad=False, gt_dynamic_model=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
    is_training = gs.get_intensity_scene_response_mlp.training
    visible_mask = prefilter_voxel(
        viewpoint_cam,
        gs,
        pipe,
        background,
        max_depth
    )
        
    frame_id = 0
    frame_count = 50
    if gt_dynamic_model is not None:
        local_frame_id = int(
            gt_dynamic_model.timestep_2_frameid[str(viewpoint_cam.image_name)]
        )
        frame_id = int(gt_dynamic_model.global_frame_indices[local_frame_id])
        frame_count = len(gt_dynamic_model.frames_data)

    xyz, color, opacity, scaling, rot, neural_opacity, mask, L_total, _density_stats = generate_neural_gaussians(
        viewpoint_cam, 
        gs, 
        visible_mask, 
        is_training = True,
        is_trick = True,
        frame_id=frame_id,
        gt_dynamic_model=gt_dynamic_model,
        max_depth=max_depth,
        frame_count=frame_count,
    )

    
    screenspace_points = torch.zeros((xyz.shape[0], 4), dtype=xyz.dtype, requires_grad=is_training, device="cuda") + 0
    if xyz.shape[0] == 0:
        rendered_image, depth, occ = _empty_lidar_render(viewpoint_cam, background)
        zero_dependency = xyz.sum() * 0.0
        rendered_image = rendered_image + zero_dependency
        depth = depth + zero_dependency
        return {
            "render": rendered_image,
            "depth": depth,
            "occ": occ,
            "viewspace_points": screenspace_points,
            "visibility_filter": torch.empty(
                (0,), dtype=torch.bool, device=xyz.device
            ),
            "radii": xyz.new_empty((0,)),
        }

    if retain_grad and screenspace_points.numel() > 0:
        screenspace_points.retain_grad()

    raster_background = background.clone()
    raster_background[1] = 1.0
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_cam.image_height),
        image_width=int(viewpoint_cam.image_width),
        bg=raster_background,
        scale_modifier=1.0,
        depth_threshold=0.001,
        viewmatrix=viewpoint_cam.world_view_transform,
        projmatrix=viewpoint_cam.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_cam.lidar_center,
        prefiltered=False,
        beam_inclinations = viewpoint_cam.beam_inclinations,  
        debug=pipe.debug,
        lidar_far = int(max_depth),
        lidar_near = int(0)
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    
    
    rendered_image, radii, allmap, pixels  = rasterizer(
        means3D = xyz,
        means2D = screenspace_points,
        shs = None,
        colors_precomp = color,
        opacities = opacity,
        scales = scaling,
        rotations = rot,
        cov3D_precomp = None)
    depth = allmap[0:1] 
    
    return {"render": rendered_image,
            "depth":depth,
            "occ":allmap[1:2],
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii
            }


def prefilter_voxel(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor,
                    max_depth, scaling_modifier=1.0, override_color=None):
    
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        bg=bg_color,
        scale_modifier=scaling_modifier,
        depth_threshold=0.001,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=1,
        campos=viewpoint_camera.lidar_center,
        prefiltered=False,
        beam_inclinations=viewpoint_camera.beam_inclinations,
        debug=pipe.debug,
        lidar_far=int(max_depth),
        lidar_near=int(1)
    )

    
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    
    means3D = pc.get_anchor

    
    
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        
        scales = pc.get_scaling
        rotations = pc.get_rotation

    
    
    
    radii_pure = rasterizer.visible_filter(
        means3D=means3D,
        scales=scales[:, :2] if scales is not None else None,  
        rotations=rotations,
        cov3D_precomp=cov3D_precomp
    )

    
    return radii_pure > 0
