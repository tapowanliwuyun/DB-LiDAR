import torch
import tinycudann as tcnn
from functools import reduce
import numpy as np
from torch_scatter import scatter_max
from utils.general_utils import inverse_sigmoid, get_expon_lr_func
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation


class TinyCudaNNMLP(nn.Module):
    def __init__(self, input_dims, output_dims, network_config):
        super().__init__()
        self.network = tcnn.Network(
            n_input_dims=input_dims,
            n_output_dims=output_dims,
            network_config=network_config,
        )

    def forward(self, inputs):
        return self.network(inputs).to(dtype=inputs.dtype)


class GaussianModel:
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    def make_mlp(self, input_dims, output_dims, output_activation="None"):
        return TinyCudaNNMLP(
            input_dims,
            output_dims,
            network_config={
                "otype": "FullyFusedMLP",
                "activation": "ReLU",
                "output_activation": output_activation,
                "n_neurons": self.feat_dim,
                "n_hidden_layers": 1,
            },
        ).cuda()

    def setup_functions(self):
        """
        初始化一组用于高斯参数变换与激活的函数指针：

        1. covariance_activation:
           - 通过 scaling（尺度）、scaling_modifier（额外缩放因子）和 rotation（旋转）构建协方差矩阵 Σ；
           - 内部先调用 build_scaling_rotation 得到 L（下三角或线性变换矩阵），
             然后计算 Σ = L @ L^T 并提取其对称部分，保证协方差矩阵是对称正定的。

        2. scaling_activation / scaling_inverse_activation:
           - scaling_activation        = torch.exp     ：保证尺度为正数；
           - scaling_inverse_activation = torch.log    ：用于将正尺度映射回网络输出空间。

        3. opacity_activation / inverse_opacity_activation:
           - opacity_activation        = torch.sigmoid ：将网络输出映射到 [0,1] 范围，用作不透明度 α；
           - inverse_opacity_activation = inverse_sigmoid：对应 sigmoid 的逆变换，用于从 α 反推原始 logit。

        4. rotation_activation:
           - rotation_activation       = torch.nn.functional.normalize：
             对旋转相关的参数向量进行归一化（例如归一化为单位四元数或单位方向），
             确保旋转表示在数值上合法、稳定。
        """
        
        
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        
        self.scaling_activation = torch.exp
        
        self.scaling_inverse_activation = torch.log
        
        self.covariance_activation = build_covariance_from_scaling_rotation
        
        self.opacity_activation = torch.sigmoid
        
        self.inverse_opacity_activation = inverse_sigmoid
        
        self.rotation_activation = torch.nn.functional.normalize


    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    def __init__(
        self,
        feat_dim: int = 32,
        n_offsets: int = 5,
        voxel_size: float = 0.01,
        update_depth: int = 3,
        update_init_factor: int = 100,
        update_hierachy_factor: int = 4,
        ratio: int = 1,
        color_channel : int = 2,
    ):
        if feat_dim != 32:
            raise ValueError("DB-LiDAR uses 32-dimensional Gaussian features.")
        if color_channel != 2:
            raise ValueError("DB-LiDAR requires intensity and ray-drop output channels.")

        
        self.feat_dim = feat_dim
        self.n_offsets = n_offsets
        self.voxel_size = voxel_size
        self.update_depth = update_depth
        self.update_init_factor = update_init_factor
        self.update_hierachy_factor = update_hierachy_factor

        
        self.color_channel = color_channel
        self.ratio = ratio

        
        self._anchor = torch.empty(0)              
        self._offset = torch.empty(0)              
        self._anchor_feat = torch.empty(0)         
        self.opacity_accum = torch.empty(0)        
        self.anchor_depth_accum = torch.empty(0)   
        self.anchor_incidence_accum = torch.empty(0)  
        self.anchor_incidence_demon = torch.empty(0)
        self._scaling = torch.empty(0)             
        self._rotation = torch.empty(0)            
        self._opacity = torch.empty(0)             
        self.max_radii2D = torch.empty(0)          
        self.offset_gradient_accum = torch.empty(0)
        self.offset_denom = torch.empty(0)         
        self.anchor_demon = torch.empty(0)         
        self._db_ngr_bias = nn.Parameter(torch.zeros(2, device="cuda"))
        self._instance_embedding = nn.Parameter(torch.zeros(feat_dim, device="cuda"))

        
        self.optimizer = None
        self.spatial_lr_scale = 0                  
        self.use_lidar_adaptive_density = True
        self.lambda_depth_grow = 0.0
        self.lambda_depth_prune = 0.0
        self.lambda_inc_grow = 0.0
        self.lambda_inc_prune = 0.0
        self.grow_min_factor = 1.0
        self.prune_min_factor = 1.0
        self.setup_functions()                     

        
        
        self.mlp_opacity = self.make_mlp(feat_dim + 4, n_offsets, "Tanh")

        self.mlp_cov = self.make_mlp(feat_dim + 4, 6 * self.n_offsets)

        self.mlp_dynamic_delta_x = self.make_mlp(feat_dim + 8 + 3 + feat_dim, 3)


        self.mlp_intensity_scene_response = self.make_mlp(feat_dim + 3, 1)
        self.mlp_intensity_measurement = self.make_mlp(2, 1)
        self.mlp_raydrop_scene_response = self.make_mlp(feat_dim + 3, 1)
        self.mlp_raydrop_measurement = self.make_mlp(2, 1)


    def eval(self):
        self.mlp_opacity.eval()
        self.mlp_cov.eval()
        self.mlp_dynamic_delta_x.eval()
        self.mlp_intensity_scene_response.eval()
        self.mlp_intensity_measurement.eval()
        self.mlp_raydrop_scene_response.eval()
        self.mlp_raydrop_measurement.eval()

    def train(self):
        self.mlp_opacity.train()
        self.mlp_cov.train()
        self.mlp_dynamic_delta_x.train()
        self.mlp_intensity_scene_response.train()
        self.mlp_intensity_measurement.train()
        self.mlp_raydrop_scene_response.train()
        self.mlp_raydrop_measurement.train()

    @property
    def get_scaling(self):
        return 1.0 * self.scaling_activation(self._scaling)

    @property
    def get_opacity_mlp(self):
        return self.mlp_opacity

    @property
    def get_cov_mlp(self):
        return self.mlp_cov

    @property
    def get_dynamic_delat_x_mlp(self):
        return self.mlp_dynamic_delta_x

    @property
    def get_intensity_scene_response_mlp(self):
        return self.mlp_intensity_scene_response

    @property
    def get_intensity_measurement_mlp(self):
        return self.mlp_intensity_measurement

    @property
    def get_raydrop_scene_response_mlp(self):
        return self.mlp_raydrop_scene_response

    @property
    def get_raydrop_measurement_mlp(self):
        return self.mlp_raydrop_measurement

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_anchor(self):
        return self._anchor

    @property
    def set_anchor(self, new_anchor):
        assert self._anchor.shape == new_anchor.shape
        del self._anchor
        torch.cuda.empty_cache()
        self._anchor = new_anchor

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(
            self.get_scaling, scaling_modifier, self._rotation
        )

    def voxelize_sample(self, data=None, voxel_size=0.01):
        if data is None or data.shape[0] == 0:
            raise ValueError("Cannot initialize Gaussian anchors from an empty point cloud.")
        np.random.shuffle(data)
        data = np.unique(np.round(data / voxel_size), axis=0) * voxel_size
        return data

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        
        self.spatial_lr_scale = spatial_lr_scale

        
        points = np.asarray(pcd.points[:: self.ratio], dtype=np.float32).copy()
        if points.shape[0] == 0:
            raise ValueError("Gaussian initialization requires at least one point.")
        points = points[np.isfinite(points).all(axis=1)]
        if points.shape[0] == 0:
            raise ValueError("Gaussian initialization requires finite point coordinates.")

        
        if self.voxel_size <= 0:
            if points.shape[0] < 4:
                raise ValueError(
                    "At least four input points are required to estimate voxel size."
                )
            init_points = torch.as_tensor(points, dtype=torch.float32, device="cuda")
            init_dist = distCUDA2(init_points).float()
            finite_distances = init_dist[torch.isfinite(init_dist)]
            if finite_distances.numel() > 0:
                median_index = max(1, finite_distances.numel() // 2)
                median_dist = torch.kthvalue(finite_distances, median_index).values
                self.voxel_size = float(median_dist.item())
            del init_dist
            del init_points
            torch.cuda.empty_cache()
            if not np.isfinite(self.voxel_size) or self.voxel_size <= 0:
                raise ValueError(
                    "Could not estimate a positive finite voxel size from input points."
                )

        
        points = self.voxelize_sample(points, voxel_size=self.voxel_size)

        if points.shape[0] < 4:
            raise ValueError(
                "Gaussian initialization requires at least four distinct input points."
            )

        
        fused_point_cloud = torch.tensor(np.asarray(points)).float().cuda()
        print("Initial voxel size: ", self.voxel_size)
        print("Voxel points size: ", points.shape)
        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        
        offsets = (
            torch.zeros((fused_point_cloud.shape[0], self.n_offsets, 3)).float().cuda()
        )

        
        anchors_feat = (
            torch.zeros((fused_point_cloud.shape[0], self.feat_dim)).float().cuda()
        )

        
        
        dist2 = torch.clamp_max(
            torch.clamp_min(distCUDA2(fused_point_cloud).float().cuda(), 0.0000001),
            1.0,
        )

        
        
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 5)

        
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        
        opacities = inverse_sigmoid(
            0.5
            * torch.ones(
                (fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"
            )
        )

        
        self._anchor = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._offset = nn.Parameter(offsets.requires_grad_(True))
        self._anchor_feat = nn.Parameter(anchors_feat.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        
        self._rotation = nn.Parameter(rots.requires_grad_(False))
        self._opacity = nn.Parameter(opacities.requires_grad_(False))

        
        self.max_radii2D = torch.zeros((self._anchor.shape[0]), device="cuda")

    def training_setup(self, training_args):
        """Configure the optimizer, learning-rate schedules, and density statistics."""
        

        
        self.opacity_accum = torch.zeros((self._anchor.shape[0], 1), device="cuda")
        self.anchor_depth_accum = torch.zeros((self._anchor.shape[0], 1), device="cuda")
        self.anchor_incidence_accum = torch.zeros((self._anchor.shape[0], 1), device="cuda")
        self.anchor_incidence_demon = torch.zeros((self._anchor.shape[0], 1), device="cuda")

        
        self.offset_gradient_accum = torch.zeros(
            (self._anchor.shape[0] * self.n_offsets, 1), device="cuda"
        )
        
        self.offset_denom = torch.zeros(
            (self._anchor.shape[0] * self.n_offsets, 1), device="cuda"
        )
        
        self.anchor_demon = torch.zeros((self._anchor.shape[0], 1), device="cuda")
        self.use_lidar_adaptive_density = getattr(
            training_args, "use_lidar_adaptive_density", False
        )
        self.lambda_depth_grow = getattr(training_args, "lambda_depth_grow", 0.0)
        self.lambda_depth_prune = getattr(training_args, "lambda_depth_prune", 0.0)
        self.lambda_inc_grow = getattr(training_args, "lambda_inc_grow", 0.0)
        self.lambda_inc_prune = getattr(training_args, "lambda_inc_prune", 0.0)
        self.grow_min_factor = getattr(training_args, "grow_min_factor", 1.0)
        self.prune_min_factor = getattr(training_args, "prune_min_factor", 1.0)

        
        
        l = [
            {
                "params": [self._anchor],
                "lr": training_args.position_lr_init,
                "name": "anchor",
            },
            {
                "params": [self._offset],
                "lr": training_args.offset_lr_init,
                "name": "offset",
            },
            {
                "params": [self._anchor_feat],
                "lr": training_args.feature_lr,
                "name": "anchor_feat",
            },
            {
                "params": [self._opacity],
                "lr": training_args.opacity_lr,
                "name": "opacity",
            },
            {
                "params": [self._scaling],
                "lr": training_args.scaling_lr,
                "name": "scaling",
            },
            {
                "params": [self._rotation],
                "lr": training_args.rotation_lr,
                "name": "rotation",
            },
            {
                "params": self.mlp_opacity.parameters(),
                "lr": training_args.mlp_opacity_lr_init,
                "name": "mlp_opacity",
            },
            {
                "params": self.mlp_cov.parameters(),
                "lr": training_args.mlp_cov_lr_init,
                "name": "mlp_cov",
            },
            {
                "params": self.mlp_dynamic_delta_x.parameters(),  
                "lr": training_args.mlp_dynamic_delta_x_lr_init,
                "name": "mlp_dynamic_delta_x",
            },
            {
                "params": [self._instance_embedding],
                "lr": training_args.mlp_dynamic_delta_x_lr_init,
                "name": "instance_embedding",
            },
            {
                "params": [self._db_ngr_bias],
                "lr": training_args.mlp_measurement_lr_init,
                "name": "db_ngr_bias",
            },
            {
                "params": self.mlp_intensity_scene_response.parameters(),
                "lr": training_args.mlp_scene_response_lr_init,
                "name": "mlp_intensity_scene_response",
            },
            {
                "params": self.mlp_raydrop_scene_response.parameters(),
                "lr": training_args.mlp_scene_response_lr_init,
                "name": "mlp_raydrop_scene_response",
            },
            {
                "params": self.mlp_intensity_measurement.parameters(),
                "lr": training_args.mlp_measurement_lr_init,
                "name": "mlp_intensity_measurement",
            },
            {
                "params": self.mlp_raydrop_measurement.parameters(),
                "lr": training_args.mlp_measurement_lr_init,
                "name": "mlp_raydrop_measurement",
            },
        ]

        
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        
        self.anchor_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init,
            lr_final=training_args.position_lr_final,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )

        
        self.offset_scheduler_args = get_expon_lr_func(
            lr_init=training_args.offset_lr_init,
            lr_final=training_args.offset_lr_final,
            lr_delay_mult=training_args.offset_lr_delay_mult,
            max_steps=training_args.offset_lr_max_steps,
        )

        
        self.mlp_opacity_scheduler_args = get_expon_lr_func(
            lr_init=training_args.mlp_opacity_lr_init,
            lr_final=training_args.mlp_opacity_lr_final,
            lr_delay_mult=training_args.mlp_opacity_lr_delay_mult,
            max_steps=training_args.mlp_opacity_lr_max_steps,
        )

        
        self.mlp_cov_scheduler_args = get_expon_lr_func(
            lr_init=training_args.mlp_cov_lr_init,
            lr_final=training_args.mlp_cov_lr_final,
            lr_delay_mult=training_args.mlp_cov_lr_delay_mult,
            max_steps=training_args.mlp_cov_lr_max_steps,
        )

        
        self.mlp_dynamic_delta_x_scheduler_args = get_expon_lr_func(
            lr_init=training_args.mlp_dynamic_delta_x_lr_init,
            lr_final=training_args.mlp_dynamic_delta_x_lr_final,
            lr_delay_mult=training_args.mlp_dynamic_delta_x_lr_delay_mult,
            max_steps=training_args.mlp_dynamic_delta_x_lr_max_steps,
        )

        
        self.mlp_scene_response_scheduler_args = get_expon_lr_func(
            lr_init=training_args.mlp_scene_response_lr_init,
            lr_final=training_args.mlp_scene_response_lr_final,
            lr_delay_mult=training_args.mlp_scene_response_lr_delay_mult,
            max_steps=training_args.mlp_scene_response_lr_max_steps,
        )
        self.mlp_measurement_scheduler_args = get_expon_lr_func(
            lr_init=training_args.mlp_measurement_lr_init,
            lr_final=training_args.mlp_measurement_lr_final,
            lr_delay_mult=training_args.mlp_measurement_lr_delay_mult,
            max_steps=training_args.mlp_measurement_lr_max_steps,
        )

        
        
        

    def update_learning_rate(self, iteration):
        """Learning rate scheduling per step"""
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "offset":
                lr = self.offset_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "anchor":
                lr = self.anchor_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "mlp_dynamic_delta_x":
                lr = self.mlp_dynamic_delta_x_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "mlp_opacity":
                lr = self.mlp_opacity_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "mlp_cov":
                lr = self.mlp_cov_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "mlp_intensity_scene_response":
                lr = self.mlp_scene_response_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "mlp_raydrop_scene_response":
                schedule_step = 0 if iteration < 3000 else iteration
                lr = self.mlp_scene_response_scheduler_args(schedule_step)
                param_group["lr"] = lr
            if param_group["name"] == "mlp_intensity_measurement":
                lr = self.mlp_measurement_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "mlp_raydrop_measurement":
                schedule_step = 0 if iteration < 3000 else iteration
                lr = self.mlp_measurement_scheduler_args(schedule_step)
                param_group["lr"] = lr


    def construct_list_of_attributes(self):
        l = ["x", "y", "z", "nx", "ny", "nz"]
        for i in range(self._offset.shape[1] * self._offset.shape[2]):
            l.append("f_offset_{}".format(i))
        for i in range(self._anchor_feat.shape[1]):
            l.append("f_anchor_feat_{}".format(i))
        l.append("opacity")
        for i in range(self._scaling.shape[1]):
            l.append("scale_{}".format(i))
        for i in range(self._rotation.shape[1]):
            l.append("rot_{}".format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        anchor = self._anchor.detach().cpu().numpy()
        normals = np.zeros_like(anchor)
        anchor_feat = self._anchor_feat.detach().cpu().numpy()
        offset = (
            self._offset.detach()
            .transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [
            (attribute, "f4") for attribute in self.construct_list_of_attributes()
        ]

        elements = np.empty(anchor.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (anchor, normals, offset, anchor_feat, opacities, scale, rotation), axis=1
        )
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, "vertex")
        PlyData([el]).write(path)

    def load_ply_sparse_gaussian(self, path):
        plydata = PlyData.read(path)

        anchor = np.stack(
            (
                np.asarray(plydata.elements[0]["x"]),
                np.asarray(plydata.elements[0]["y"]),
                np.asarray(plydata.elements[0]["z"]),
            ),
            axis=1,
        ).astype(np.float32)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis].astype(
            np.float32
        )

        scale_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("scale_")
        ]
        scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
        scales = np.zeros((anchor.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(
                np.float32
            )

        rot_names = [
            p.name for p in plydata.elements[0].properties if p.name.startswith("rot")
        ]
        rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
        rots = np.zeros((anchor.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(np.float32)

        
        anchor_feat_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("f_anchor_feat")
        ]
        anchor_feat_names = sorted(
            anchor_feat_names, key=lambda x: int(x.split("_")[-1])
        )
        anchor_feats = np.zeros((anchor.shape[0], len(anchor_feat_names)))
        for idx, attr_name in enumerate(anchor_feat_names):
            anchor_feats[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(
                np.float32
            )

        offset_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("f_offset")
        ]
        offset_names = sorted(offset_names, key=lambda x: int(x.split("_")[-1]))
        offsets = np.zeros((anchor.shape[0], len(offset_names)))
        for idx, attr_name in enumerate(offset_names):
            offsets[:, idx] = np.asarray(plydata.elements[0][attr_name]).astype(
                np.float32
            )
        if offsets.shape[0] == 0:
            offsets = np.zeros((0,3,6))
        else:
            offsets = offsets.reshape((offsets.shape[0], 3, -1))

        self._anchor_feat = nn.Parameter(
            torch.tensor(anchor_feats, dtype=torch.float, device="cuda").requires_grad_(
                True
            )
        )

        self._offset = nn.Parameter(
            torch.tensor(offsets, dtype=torch.float, device="cuda")
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        self._anchor = nn.Parameter(
            torch.tensor(anchor, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._opacity = nn.Parameter(
            torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(
                True
            )
        )
        self._scaling = nn.Parameter(
            torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True)
        )

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group["params"][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if (
                "mlp" in group["name"]
                or "conv" in group["name"]
                or "feat_base" in group["name"]
                or "embedding" in group["name"]
                or "db_ngr_bias" in group["name"]
            ):
                continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0
                )
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                    dim=0,
                )

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    
    def training_statis(self, viewspace_point_tensor_grad, opacity, update_filter,
                        offset_selection_mask, anchor_visible_mask, density_stats=None,
                        abs_grad_f=1.0):
        """Accumulate anchor opacity, range, incidence, and offset-gradient statistics."""

        
        
        temp_opacity = opacity.clone().view(-1).detach()
        
        temp_opacity[temp_opacity < 0] = 0

        
        temp_opacity = temp_opacity.view([-1, self.n_offsets])
        
        
        self.opacity_accum[anchor_visible_mask] += temp_opacity.mean(dim=1, keepdim=True)

        
        
        self.anchor_demon[anchor_visible_mask] += 1
        if self.use_lidar_adaptive_density and density_stats is not None:
            anchor_depth = density_stats.get("anchor_depth")
            anchor_incidence = density_stats.get("anchor_incidence")
            anchor_incidence_valid = density_stats.get("anchor_incidence_valid")
            if anchor_depth is not None:
                anchor_depth = anchor_depth.detach().reshape(-1, 1)
                self.anchor_depth_accum[anchor_visible_mask] += anchor_depth
            if anchor_incidence is not None and anchor_incidence_valid is not None:
                anchor_incidence = anchor_incidence.detach().reshape(-1, 1)
                anchor_incidence_valid = anchor_incidence_valid.detach().reshape(-1, 1)
                visible_anchor_indices = torch.where(anchor_visible_mask)[0]
                valid_incidence_mask = anchor_incidence_valid.squeeze(1)
                valid_anchor_indices = visible_anchor_indices[valid_incidence_mask]
                self.anchor_incidence_accum[valid_anchor_indices] += anchor_incidence[
                    valid_incidence_mask
                ]
                self.anchor_incidence_demon[valid_anchor_indices] += 1

        
        
        anchor_visible_mask = (
            anchor_visible_mask.unsqueeze(dim=1).repeat([1, self.n_offsets]).view(-1)
        )

        
        combined_mask = torch.zeros_like(
            self.offset_gradient_accum, dtype=torch.bool
        ).squeeze(dim=1)

        
        
        combined_mask[anchor_visible_mask] = offset_selection_mask

        
        temp_mask = combined_mask.clone()
        
        
        
        
        
        
        
        
        combined_mask[temp_mask] = update_filter

        
        
        
        if viewspace_point_tensor_grad.shape[1] == 4:
            grad_norm = torch.norm(
                viewspace_point_tensor_grad[update_filter, 2:], dim=-1, keepdim=True
            )
        else:
            grad_norm = torch.norm(
                viewspace_point_tensor_grad[update_filter, :2], dim=-1, keepdim=True
            )

        
        self.offset_gradient_accum[combined_mask] += grad_norm
        
        self.offset_denom[combined_mask] += 1

    def _prune_anchor_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if (
                "mlp" in group["name"]
                or "conv" in group["name"]
                or "feat_base" in group["name"]
                or "embedding" in group["name"]
                or "db_ngr_bias" in group["name"]
            ):
                continue

            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    (group["params"][0][mask].requires_grad_(True))
                )
                self.optimizer.state[group["params"][0]] = stored_state
                if group["name"] == "scaling":
                    scales = group["params"][0]
                    temp = scales[:, 3:]
                    temp[temp > 0.05] = 0.05
                    group["params"][0][:, 3:] = temp
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )
                if group["name"] == "scaling":
                    scales = group["params"][0]
                    temp = scales[:, 3:]
                    temp[temp > 0.05] = 0.05
                    group["params"][0][:, 3:] = temp
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def prune_anchor(self, mask):
        valid_points_mask = ~mask

        optimizable_tensors = self._prune_anchor_optimizer(valid_points_mask)

        self._anchor = optimizable_tensors["anchor"]
        self._offset = optimizable_tensors["offset"]
        self._anchor_feat = optimizable_tensors["anchor_feat"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

    def anchor_growing(self, grads, threshold, offset_mask, anchor_grow_factors=None):
        """
        功能：
            基于当前 offset-Gaussian 的梯度信息，对“高梯度区域”进行多层级（hierarchical）的
            新 anchor 生长（densification），从而在几何 / 外观复杂区域增加更多高斯以提升表示能力。

        大致流程：
            1）根据多层级阈值，从 grads 中选出梯度较大的 offsets 作为候选；
            2）在候选点上进行一定的随机子采样，避免一次性新增过多 anchor；
            3）将候选 offset 映射到粗网格（voxel）坐标，用 voxel 化去重，防止在同一 voxel 中重复添加多个 anchor；
            4）对每个新的 voxel 位置创建一个新的 anchor（以及对应的 scaling/rotation/opacity/feat/offset）；
            5）扩展统计量（anchor_demon、opacity_accum 等），并通过 cat_tensors_to_optimizer 将新参数拼接回优化器。

        输入参数：
            grads        : Tensor，形状约为 [N_offsets_total, 1] 或 [N_offsets_total]，
                           表示每个 offset 对应的梯度统计（通常为 viewspace_point_tensor 的平均梯度范数）。
            threshold    : float，对应 densify 时的基础梯度阈值（初始层级的 grad 门限）。
            offset_mask  : Bool Tensor，形状 [N_offsets_total]，进一步约束哪些 offsets 允许参与生长
                           （例如由 opacity / 可见性 / 有效性筛选得到）。

        输出：
            无显式返回值。
            但会在类内部产生“副作用”：
                - 扩展 _anchor / _scaling / _rotation / _anchor_feat / _offset / _opacity 等参数张量；
                - 扩展 anchor_demon / opacity_accum 等统计量；
                - 通过 cat_tensors_to_optimizer(...) 更新 optimizer 中的参数组（使优化器感知新 anchor）。

        注意：
            - 本函数在 densification 阶段（如 iterations % update_interval == 0）被调用；
            - 通过多层级阈值（update_depth、update_hierachy_factor）+ 随机子采样控制新增点的数量和尺度。
        """

        
        init_length = self._anchor.shape[0] * self.n_offsets

        
        for i in range(self.update_depth):
            
            cur_threshold = threshold * ((self.update_hierachy_factor // 2) ** i)

            
            if anchor_grow_factors is not None and anchor_grow_factors.numel() > 0:
                offset_grow_factors = (
                    anchor_grow_factors.reshape(-1, 1)
                    .repeat([1, self.n_offsets])
                    .view(-1)
                    .to(grads.device)
                )
                candidate_mask = grads >= (cur_threshold * offset_grow_factors)
            else:
                candidate_mask = grads >= cur_threshold
            
            candidate_mask = torch.logical_and(candidate_mask, offset_mask)

            
            rand_mask = torch.rand_like(candidate_mask.float()) > (0.5 ** (i + 1))
            rand_mask = rand_mask.cuda()
            candidate_mask = torch.logical_and(candidate_mask, rand_mask)

            
            length_inc = self._anchor.shape[0] * self.n_offsets - init_length
            if length_inc == 0:
                
                
                if i > 0:
                    continue
            else:
                
                
                candidate_mask = torch.cat(
                    [
                        candidate_mask,
                        torch.zeros(length_inc, dtype=torch.bool, device="cuda"),
                    ],
                    dim=0,
                )

            
            all_xyz = self._anchor.unsqueeze(
                dim=1
            ) + self._offset * self.get_scaling[:, :3].unsqueeze(dim=1)

            
            
            size_factor = self.update_init_factor // (self.update_hierachy_factor**i)
            cur_size = self.voxel_size * size_factor

            
            grid_coords = torch.round(self._anchor / cur_size).int()

            
            selected_xyz = all_xyz.view([-1, 3])[candidate_mask]
            
            selected_grid_coords = torch.round(selected_xyz / cur_size).int()
            
            selected_grid_coords_unique, inverse_indices = torch.unique(
                selected_grid_coords, return_inverse=True, dim=0
            )

            
            use_chunk = True
            if use_chunk:
                chunk_size = 4096
                
                max_iters = grid_coords.shape[0] // chunk_size + (
                    1 if grid_coords.shape[0] % chunk_size != 0 else 0
                )
                remove_duplicates_list = []
                for i in range(max_iters):
                    
                    cur_remove_duplicates = (
                        (
                            selected_grid_coords_unique.unsqueeze(1)
                            == grid_coords[i * chunk_size : (i + 1) * chunk_size, :]
                        )
                        .all(-1)
                        .any(-1)
                        .view(-1)
                    )
                    remove_duplicates_list.append(cur_remove_duplicates)

                
                if len(remove_duplicates_list) == 0:
                    return
                
                remove_duplicates = reduce(torch.logical_or, remove_duplicates_list)
            else:
                
                remove_duplicates = (
                    (selected_grid_coords_unique.unsqueeze(1) == grid_coords)
                    .all(-1)
                    .any(-1)
                    .view(-1)
                )

            
            remove_duplicates = ~remove_duplicates
            
            candidate_anchor = selected_grid_coords_unique[remove_duplicates] * cur_size

            
            if candidate_anchor.shape[0] > 0:
                
                new_scaling = (
                    torch.ones_like(candidate_anchor)
                    .repeat([1, 2])[:, :5]
                    .float()
                    .cuda()
                    * cur_size
                )
                new_scaling = torch.log(new_scaling)

                
                new_rotation = torch.zeros(
                    [candidate_anchor.shape[0], 4], device=candidate_anchor.device
                ).float()
                new_rotation[:, 0] = 1.0

                
                new_opacities = inverse_sigmoid(
                    0.1
                    * torch.ones(
                        (candidate_anchor.shape[0], 1), dtype=torch.float, device="cuda"
                    )
                )

                
                
                new_feat = (
                    self._anchor_feat.unsqueeze(dim=1)
                    .repeat([1, self.n_offsets, 1])
                    .view([-1, self.feat_dim])[candidate_mask]
                )

                new_feat = scatter_max(
                    new_feat,
                    inverse_indices.unsqueeze(1).expand(-1, new_feat.size(1)),
                    dim=0,
                )[0][remove_duplicates]

                
                new_offsets = (
                    torch.zeros_like(candidate_anchor)
                    .unsqueeze(dim=1)
                    .repeat([1, self.n_offsets, 1])
                    .float()
                    .cuda()
                )

                
                d = {
                    "anchor": candidate_anchor,
                    "scaling": new_scaling,
                    "rotation": new_rotation,
                    "anchor_feat": new_feat,
                    "offset": new_offsets,
                    "opacity": new_opacities,
                }

                
                temp_anchor_demon = torch.cat(
                    [
                        self.anchor_demon,
                        torch.zeros([new_opacities.shape[0], 1], device="cuda").float(),
                    ],
                    dim=0,
                )
                del self.anchor_demon
                self.anchor_demon = temp_anchor_demon

                
                temp_opacity_accum = torch.cat(
                    [
                        self.opacity_accum,
                        torch.zeros([new_opacities.shape[0], 1], device="cuda").float(),
                    ],
                    dim=0,
                )
                del self.opacity_accum
                self.opacity_accum = temp_opacity_accum
                temp_anchor_depth_accum = torch.cat(
                    [
                        self.anchor_depth_accum,
                        torch.zeros([new_opacities.shape[0], 1], device="cuda").float(),
                    ],
                    dim=0,
                )
                del self.anchor_depth_accum
                self.anchor_depth_accum = temp_anchor_depth_accum
                temp_anchor_incidence_accum = torch.cat(
                    [
                        self.anchor_incidence_accum,
                        torch.zeros([new_opacities.shape[0], 1], device="cuda").float(),
                    ],
                    dim=0,
                )
                del self.anchor_incidence_accum
                self.anchor_incidence_accum = temp_anchor_incidence_accum
                self.anchor_incidence_demon = torch.cat(
                    [
                        self.anchor_incidence_demon,
                        torch.zeros([new_opacities.shape[0], 1], device="cuda").float(),
                    ],
                    dim=0,
                )

                
                torch.cuda.empty_cache()

                
                optimizable_tensors = self.cat_tensors_to_optimizer(d)
                self._anchor = optimizable_tensors["anchor"]
                self._scaling = optimizable_tensors["scaling"]
                self._rotation = optimizable_tensors["rotation"]
                self._anchor_feat = optimizable_tensors["anchor_feat"]
                self._offset = optimizable_tensors["offset"]
                self._opacity = optimizable_tensors["opacity"]



    def adjust_anchor(self, check_interval=100, success_threshold=0.8, grad_threshold=0.0001, min_opacity=0.005, abs_grad_f = 1.0):
        
        grads = self.offset_gradient_accum / self.offset_denom  
        grads[grads.isnan()] = 0.0
        grads_norm = torch.norm(grads, dim=-1)
        anchor_grow_factors = torch.ones_like(self.anchor_demon)
        if self.use_lidar_adaptive_density and self.anchor_demon.numel() > 0:
            valid_anchor_stats = self.anchor_demon > 0
            anchor_depth_mean = torch.zeros_like(self.anchor_demon)
            anchor_incidence_mean = torch.ones_like(self.anchor_demon)
            anchor_depth_mean[valid_anchor_stats] = (
                self.anchor_depth_accum[valid_anchor_stats]
                / self.anchor_demon[valid_anchor_stats].clamp_min(1.0)
            ).clamp(0.0, 1.0)
            valid_incidence_stats = self.anchor_incidence_demon > 0
            anchor_incidence_mean[valid_incidence_stats] = (
                self.anchor_incidence_accum[valid_incidence_stats]
                / self.anchor_incidence_demon[valid_incidence_stats].clamp_min(1.0)
            ).clamp(0.0, 1.0)
            grazing_mean = 1.0 - anchor_incidence_mean
            anchor_grow_factors = torch.clamp(
                1.0
                - self.lambda_depth_grow * anchor_depth_mean
                - self.lambda_inc_grow * grazing_mean,
                min=self.grow_min_factor,
                max=1.0,
            )
        offset_mask = (
            self.offset_denom > check_interval * success_threshold * 0.5
        ).squeeze(dim=1)

        self.anchor_growing(
            grads_norm,
            grad_threshold * abs_grad_f,
            offset_mask,
            anchor_grow_factors.squeeze(dim=1),
        )

        
        self.offset_denom[offset_mask] = 0
        padding_offset_demon = torch.zeros(
            [self._anchor.shape[0] * self.n_offsets - self.offset_denom.shape[0], 1],
            dtype=torch.int32,
            device=self.offset_denom.device,
        )
        self.offset_denom = torch.cat([self.offset_denom, padding_offset_demon], dim=0)

        self.offset_gradient_accum[offset_mask] = 0
        padding_offset_gradient_accum = torch.zeros(
            [
                self._anchor.shape[0] * self.n_offsets
                - self.offset_gradient_accum.shape[0],
                1,
            ],
            dtype=torch.int32,
            device=self.offset_gradient_accum.device,
        )
        self.offset_gradient_accum = torch.cat(
            [self.offset_gradient_accum, padding_offset_gradient_accum], dim=0
        )

        
        anchor_prune_factors = torch.ones_like(self.anchor_demon)
        if self.use_lidar_adaptive_density and self.anchor_demon.numel() > 0:
            valid_anchor_stats = self.anchor_demon > 0
            anchor_depth_mean = torch.zeros_like(self.anchor_demon)
            anchor_incidence_mean = torch.ones_like(self.anchor_demon)
            anchor_depth_mean[valid_anchor_stats] = (
                self.anchor_depth_accum[valid_anchor_stats]
                / self.anchor_demon[valid_anchor_stats].clamp_min(1.0)
            ).clamp(0.0, 1.0)
            valid_incidence_stats = self.anchor_incidence_demon > 0
            anchor_incidence_mean[valid_incidence_stats] = (
                self.anchor_incidence_accum[valid_incidence_stats]
                / self.anchor_incidence_demon[valid_incidence_stats].clamp_min(1.0)
            ).clamp(0.0, 1.0)
            grazing_mean = 1.0 - anchor_incidence_mean
            anchor_prune_factors = torch.clamp(
                1.0
                - self.lambda_depth_prune * anchor_depth_mean
                - self.lambda_inc_prune * grazing_mean,
                min=self.prune_min_factor,
                max=1.0,
            )
        effective_min_opacity = min_opacity * anchor_prune_factors
        prune_mask = (self.opacity_accum < effective_min_opacity * self.anchor_demon).squeeze(
            dim=1
        )
        anchors_mask = (self.anchor_demon > check_interval * success_threshold).squeeze(
            dim=1
        )  
        prune_mask = torch.logical_and(prune_mask, anchors_mask)  

        
        offset_denom = self.offset_denom.view([-1, self.n_offsets])[~prune_mask]
        offset_denom = offset_denom.view([-1, 1])
        del self.offset_denom
        self.offset_denom = offset_denom

        offset_gradient_accum = self.offset_gradient_accum.view([-1, self.n_offsets])[
            ~prune_mask
        ]
        offset_gradient_accum = offset_gradient_accum.view([-1, 1])
        del self.offset_gradient_accum
        self.offset_gradient_accum = offset_gradient_accum

        
        if anchors_mask.sum() > 0:
            self.opacity_accum[anchors_mask] = torch.zeros(
                [anchors_mask.sum(), 1], device="cuda"
            ).float()
            self.anchor_demon[anchors_mask] = torch.zeros(
                [anchors_mask.sum(), 1], device="cuda"
            ).float()
            self.anchor_depth_accum[anchors_mask] = torch.zeros(
                [anchors_mask.sum(), 1], device="cuda"
            ).float()
            self.anchor_incidence_accum[anchors_mask] = torch.zeros(
                [anchors_mask.sum(), 1], device="cuda"
            ).float()
            self.anchor_incidence_demon[anchors_mask] = torch.zeros(
                [anchors_mask.sum(), 1], device="cuda"
            ).float()

        temp_opacity_accum = self.opacity_accum[~prune_mask]
        del self.opacity_accum
        self.opacity_accum = temp_opacity_accum

        temp_anchor_demon = self.anchor_demon[~prune_mask]
        del self.anchor_demon
        self.anchor_demon = temp_anchor_demon
        temp_anchor_depth_accum = self.anchor_depth_accum[~prune_mask]
        del self.anchor_depth_accum
        self.anchor_depth_accum = temp_anchor_depth_accum
        temp_anchor_incidence_accum = self.anchor_incidence_accum[~prune_mask]
        del self.anchor_incidence_accum
        self.anchor_incidence_accum = temp_anchor_incidence_accum
        temp_anchor_incidence_demon = self.anchor_incidence_demon[~prune_mask]
        del self.anchor_incidence_demon
        self.anchor_incidence_demon = temp_anchor_incidence_demon

        if prune_mask.shape[0] > 0:
            self.prune_anchor(prune_mask)

        self.max_radii2D = torch.zeros((self._anchor.shape[0]), device="cuda")

    def save_mlp_checkpoints(self, path):
        mkdir_p(path)
        checkpoint = {
            "mlp_backend": "tiny-cuda-nn@78a14fe8c292a69f54e6d0d47a09f52b777127e1",
            "db_ngr_architecture": "four_mlp_per_attribute_v1",
            "opacity_mlp": self.mlp_opacity.state_dict(),
            "cov_mlp": self.mlp_cov.state_dict(),
            "dynamic_delta_x_mlp": self.mlp_dynamic_delta_x.state_dict(),
            "instance_embedding": self._instance_embedding.detach(),
            "db_ngr_bias": self._db_ngr_bias.detach(),
            "intensity_scene_response_mlp": self.mlp_intensity_scene_response.state_dict(),
            "intensity_measurement_mlp": self.mlp_intensity_measurement.state_dict(),
            "raydrop_scene_response_mlp": self.mlp_raydrop_scene_response.state_dict(),
            "raydrop_measurement_mlp": self.mlp_raydrop_measurement.state_dict(),
        }
        torch.save(checkpoint, os.path.join(path, "checkpoints.pth"))

    def load_mlp_checkpoints(self, path):
        checkpoint = torch.load(
            os.path.join(path, "checkpoints.pth"),
            map_location=self._anchor.device,
        )
        expected_backend = (
            "tiny-cuda-nn@78a14fe8c292a69f54e6d0d47a09f52b777127e1"
        )
        if checkpoint.get("mlp_backend") != expected_backend:
            raise ValueError(
                "This checkpoint does not use the DB-LiDAR tiny-cuda-nn MLP format. "
                "Train a new model with the pinned tiny-cuda-nn version."
            )
        architecture = checkpoint.get("db_ngr_architecture")
        if architecture not in {None, "four_mlp_per_attribute_v1"}:
            raise ValueError(
                "This checkpoint uses a different DB-NGR architecture."
            )

        modules = {
            "opacity_mlp": self.mlp_opacity,
            "cov_mlp": self.mlp_cov,
            "dynamic_delta_x_mlp": self.mlp_dynamic_delta_x,
        }
        if architecture == "four_mlp_per_attribute_v1":
            modules.update({
                "intensity_scene_response_mlp": self.mlp_intensity_scene_response,
                "intensity_measurement_mlp": self.mlp_intensity_measurement,
                "raydrop_scene_response_mlp": self.mlp_raydrop_scene_response,
                "raydrop_measurement_mlp": self.mlp_raydrop_measurement,
            })
        else:
            modules.update({
                "color_mlp": self.mlp_intensity_scene_response,
                "color_new2_mlp": self.mlp_intensity_measurement,
                "raydrop_mlp": self.mlp_raydrop_scene_response,
                "raydrop_new2_mlp": self.mlp_raydrop_measurement,
            })
        for name, module in modules.items():
            module.load_state_dict(checkpoint[name])

        self._instance_embedding.data.copy_(checkpoint["instance_embedding"])
        self._db_ngr_bias.data.copy_(checkpoint["db_ngr_bias"])
        self.train()
