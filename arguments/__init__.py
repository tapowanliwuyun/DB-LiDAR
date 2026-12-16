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

from argparse import ArgumentParser
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.caseid = 'Nothing'
        self.block_id = 0
        self.max_depth = 60
        self.color_channel = 2 
        self.feat_dim = 32
        self.n_offsets = 6
        self.voxel_size =  0 
        self.update_depth = 3
        self.update_init_factor = 16
        self.update_hierachy_factor = 4

        self._source_path = ""
        self._model_path = ""
        self._white_background = False
        self.data_device = "cuda"
        self.ratio = 1 

        self.is_render_all_model = True  
        self.is_render_only_background = False
        self.is_render_only_dynamic = False
        self.version_tag = None


        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 4000
        self.position_lr_init = 0.0
        self.position_lr_final = 0.0
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 10000
        
        self.offset_lr_init = 0.01
        self.offset_lr_final = 0.0001
        self.offset_lr_delay_mult = 0.01
        self.offset_lr_max_steps = 7000

        self.feature_lr = 0.005
        self.opacity_lr = 0.02
        self.scaling_lr = 0.007
        self.rotation_lr = 0.002
        
        
        self.mlp_opacity_lr_init = 0.002
        self.mlp_opacity_lr_final = 0.0002
        self.mlp_opacity_lr_delay_mult = 0.01
        self.mlp_opacity_lr_max_steps = 10000

        self.mlp_cov_lr_init = 0.004
        self.mlp_cov_lr_final = 0.0004
        self.mlp_cov_lr_delay_mult = 0.01
        self.mlp_cov_lr_max_steps = 10000

        self.mlp_dynamic_delta_x_lr_init = 0.001
        self.mlp_dynamic_delta_x_lr_final = 0.0001
        self.mlp_dynamic_delta_x_lr_delay_mult = 0.01
        self.mlp_dynamic_delta_x_lr_max_steps = 7000
        
        self.mlp_scene_response_lr_init = 0.008
        self.mlp_scene_response_lr_final = 0.00005
        self.mlp_scene_response_lr_delay_mult = 0.01
        self.mlp_scene_response_lr_max_steps = 10000

        self.mlp_measurement_lr_init = 0.008
        self.mlp_measurement_lr_final = 0.00005
        self.mlp_measurement_lr_delay_mult = 0.01
        self.mlp_measurement_lr_max_steps = 10000

        
        
        
        

        self.lambda_dssim = 0.2
        self.lambda_cd = 0.5
        
        
        self.start_stat = 500
        self.update_from = 500
        self.update_interval = 100
        self.update_until = 2500
        
        self.min_opacity = 0.005
        self.success_threshold = 0.5 
        self.densify_grad_threshold = 0.006
        self.densify_until_num_points = 1000000 
        self.use_lidar_adaptive_density = True 
        self.lambda_depth_grow = 0.35
        self.lambda_depth_prune = 0.25
        self.lambda_inc_grow = 0.25
        self.lambda_inc_prune = 0.15
        self.grow_min_factor = 0.5
        self.prune_min_factor = 0.5

        super().__init__(parser, "Optimization Parameters")

