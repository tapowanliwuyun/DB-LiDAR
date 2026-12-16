import numpy as np
from pathlib import Path
import json
import os
import pickle
import open3d as o3d

from utils.lidar_utils import lidar_to_pano_with_intensities
from tqdm import tqdm


WAYMO_OBJECT_TYPES = {
    0: "UNKNOWN",
    1: "VEHICLE",
    2: "PEDESTRIAN",
    3: "SIGN",
    4: "CYCLIST",
}


def normalize_waymo_object_type(object_type):
    if isinstance(object_type, (int, np.integer)):
        return WAYMO_OBJECT_TYPES.get(int(object_type), str(int(object_type)))

    normalized_type = str(object_type).upper()
    if normalized_type.startswith("TYPE_"):
        normalized_type = normalized_type[5:]
    return normalized_type


class Waymo_Dataloader:
    '''
    '''
    def __init__(self, args, train=True, train_frame_times=None, diff_lidar_xyz=None):
        
        self.diff_lidar_xyz = diff_lidar_xyz 

        self.train = train 

        
        self.root_path = args.source_path
        self.case = args.caseid

        
        self.meta_info_path = self.root_path + "/meta_infos/" + self.case+ ".pkl"

        
        
        self.frames_data = None
        with open(self.meta_info_path, 'rb') as pickle_file:
            all_data = pickle.load(pickle_file)
            
            self.frames_data = all_data['frames']
            print("[ Info ] this case have {} frames totally".format(len(self.frames_data)))
        self.global_timestamp_to_index = {
            str(frame["log_time_stamp"]): frame_index
            for frame_index, frame in enumerate(self.frames_data)
        }

        
        
        beam_inclinations = np.asarray(
            np.load(
                os.path.join(
                    self.root_path,
                    "temp",
                    self.case,
                    "beam_inclinations",
                    "beam_inclinations.npy",
                )
            ),
            dtype=np.float32,
        ).reshape(-1)
        if beam_inclinations.size < 2 or not np.isfinite(beam_inclinations).all():
            raise ValueError("LiDAR beam inclinations must contain at least two finite angles.")
        beam_steps = np.diff(beam_inclinations)
        if np.all(beam_steps < 0):
            beam_inclinations = beam_inclinations[::-1].copy()
        elif not np.all(beam_steps > 0):
            raise ValueError("LiDAR beam inclinations must be strictly monotonic.")
        self.beam_inclinations = beam_inclinations.tolist()

        
        self.laser_calibrations = np.load(os.path.join(self.root_path, "laser_calibrations", self.case, "laser_calibrations/laser_calibrations.npz"))
        
        self.extrinsic = self.laser_calibrations['extrinsic'][0] 
        print("beam_inclinations", self.beam_inclinations)

        
        
        
        if "segment" in args.caseid:
            self.W_lidar = int(2650)
            self.H_lidar = int(64)
        elif "2013" in args.caseid:
            self.W_lidar = int(1030)
            self.H_lidar = int(64)
        else:
            self.W_lidar = int(2650)
            self.H_lidar = int(64)


        
        self.max_frame_num = len(train_frame_times)
        self.max_depth = args.max_depth 
        print("max_depth", self.max_depth)

        
        
        self.aabb_min = np.ones(3, dtype=np.float32)*(10000000)
        self.aabb_max = np.ones(3, dtype=np.float32)*(-10000000)

        

        
        self.pcds = [] 
        self.l2ws = [] 
        self.timestep_2_frameid = dict() 
        self.frameid_2_timestep = [] 
        self.global_frame_indices = []

        
        
        
        self.pcds, self.l2ws = self.load_pcds(
            args,
            frames=self.frames_data,
            train_frame_times=train_frame_times,
            frame_num=self.max_frame_num,
        )

        
        
        self.obj_id_list = self.load_dynamic_obj_id_list()

        
        self.obj_frames_id = dict()  
        self.obj_global_frame_indices = dict()

        
        self.obj_pcd = dict() 
        self.obj_reference_pcd = dict()

        
        
        self.obj_o2l = dict() 
        self.obj_type = dict()

        
        if self.obj_id_list is not None:
            for obj_id in self.obj_id_list:
                self.obj_pcd[str(obj_id)], self.obj_type[str(obj_id)] = self.load_dynamic_pcd(str(obj_id))


        
        
        if train:
            self.static_pcd = self.load_static_scene()

        
        
        self.range_views, self.masks = self.load_rangeview(self.H_lidar,self.W_lidar)

    def load_static_scene(self):
        '''
        waymo 的数据没有拿到每帧点云的动态语义信息，
        因此这里直接加载离线拼接好的静态场景结果（全局静态点云），
        然后再按 AABB 裁剪到我们关心的范围内。
        这样做的代价是首次加载和过滤可能比较耗时。
        '''

        
        
        
        static_pcd_path = os.path.join(self.root_path, "recon_related", self.case, "static_recon_voxels.pcd")

        
        static_pcd = np.array(o3d.io.read_point_cloud(static_pcd_path).points, dtype=np.float32)

        
        
        
        
        within_aabb = np.all((static_pcd >= self.aabb_min) & (static_pcd <= self.aabb_max), axis=1)

        
        final_static_pcd = static_pcd[within_aabb]

        
        return final_static_pcd

    def load_dynamic_obj_id_list(self):
        '''
        从文件夹加载动态物体ID
        return: 一个存储ID的list
        '''
        dynamic_obj_path = self.root_path + '/temp/' + self.case + '/occ/preproc/dynamic/objects'
        directory_path = Path(dynamic_obj_path)
        obj_id_list = None
        if directory_path.exists():
            obj_id_list = [int(item.name) for item in directory_path.iterdir() if item.is_dir()]
        
        return obj_id_list

    def load_dynamic_pcd(self, object_id):
        """
        加载指定 object_id 的所有帧上的点云，将其拼接为一个完整物体的点云；
        同时记录该物体在每一帧中的出现情况以及对应的物体到 LiDAR 的位姿变换。

        return:
            obj_pcd : (N, 3) float32，当前 obj 的拼接点云
                      （已经从 vertices.txt 或 stitch.pcd 读出）
        """
        
        cor_frames = []
        global_frame_indices = []
        
        
        obj_b2ls = dict()
        all_obj_b2ls = dict()

        
        dynamic_obj_path = self.root_path + '/temp/' + self.case + '/occ/preproc/dynamic/objects/' + object_id

        
        info_json = dynamic_obj_path + '/info.json'
        
        data = None
        with open(info_json, 'r') as file:
            datas = json.load(file)
            
            data = datas["tracks"]

        
        pcd_path = os.path.join(dynamic_obj_path, "vertices.txt")
        obj_pcd = None
        if os.path.isfile(pcd_path) and os.path.getsize(pcd_path) > 0:
            point_values = np.loadtxt(pcd_path, dtype=np.float32, ndmin=2)
            if point_values.shape[1] < 3:
                raise ValueError(
                    f"Expected at least three columns in {pcd_path}, got {point_values.shape[1]}."
                )
            obj_pcd = point_values[:, :3]

        if obj_pcd is None or obj_pcd.shape[0] == 0:
            pcd_path = os.path.join(dynamic_obj_path, "stitch.pcd")
            if os.path.exists(pcd_path):
                obj_pcd = np.asarray(
                    o3d.io.read_point_cloud(pcd_path).points,
                    dtype=np.float32,
                ).reshape(-1, 3)
            else:
                obj_pcd = np.empty((0, 3), dtype=np.float32)

        obj_pcd = obj_pcd[np.isfinite(obj_pcd).all(axis=1)]
        if obj_pcd.shape[0] == 0 and self.train:
            raise ValueError(
                f"Dynamic instance {object_id} has no point cloud for training initialization."
            )

        
        
        object_type = "UNKNOWN"
        for key, value in data.items():
            
            b2l = np.array(value["T_b2l"], dtype=np.float32).reshape(4,4)
            object_type = normalize_waymo_object_type(value["type"])

            normalized_key = str(key)
            if normalized_key.isdigit() and int(normalized_key) < 200:
                normalized_key = normalized_key.zfill(3)
            all_obj_b2ls[normalized_key] = b2l

            global_frame_index = self.global_timestamp_to_index.get(str(key))
            if global_frame_index is None and normalized_key.isdigit():
                candidate_index = int(normalized_key)
                if candidate_index < len(self.frames_data):
                    global_frame_index = candidate_index
            if global_frame_index is not None:
                global_frame_indices.append(global_frame_index)
            
            
            if (not self.train) and (self.diff_lidar_xyz is not None):
                b2l = self.apply_lidar_translation_to_b2l(b2l, self.diff_lidar_xyz)
            
            
            key = normalized_key
            
            if key in self.timestep_2_frameid:  
                cor_frames.append(self.timestep_2_frameid[key])
                
                obj_b2ls[str(self.timestep_2_frameid[key])] = b2l
            else:
                continue
        
        self.obj_frames_id.update({object_id : cor_frames})
        self.obj_global_frame_indices[object_id] = sorted(
            set(global_frame_indices)
        )
        
        self.obj_o2l.update({object_id : obj_b2ls})

        frame_point_clouds = []
        for point_cloud_path in Path(dynamic_obj_path).glob("*.pcd"):
            timestamp = point_cloud_path.stem
            if timestamp.isdigit() and int(timestamp) < 200:
                timestamp = timestamp.zfill(3)
            if timestamp in all_obj_b2ls:
                frame_point_clouds.append((timestamp, point_cloud_path))

        def timestamp_sort_key(item):
            timestamp = item[0]
            if timestamp.isdigit():
                return (0, int(timestamp))
            return (1, timestamp)

        for timestamp, reference_path in sorted(
            frame_point_clouds, key=timestamp_sort_key
        ):
            reference_pcd_lidar = np.asarray(
                o3d.io.read_point_cloud(str(reference_path)).points,
                dtype=np.float32,
            ).reshape(-1, 3)
            reference_pcd_lidar = reference_pcd_lidar[
                np.isfinite(reference_pcd_lidar).all(axis=1)
            ]
            if reference_pcd_lidar.shape[0] == 0:
                continue

            lidar_to_object = np.linalg.inv(all_obj_b2ls[timestamp])
            reference_pcd_homogeneous = np.concatenate(
                [
                    reference_pcd_lidar,
                    np.ones((reference_pcd_lidar.shape[0], 1), dtype=np.float32),
                ],
                axis=1,
            )
            self.obj_reference_pcd[object_id] = (
                reference_pcd_homogeneous @ lidar_to_object.T
            )[:, :3]
            break
        if (
            self.train
            and object_type == "PEDESTRIAN"
            and object_id not in self.obj_reference_pcd
        ):
            raise ValueError(
                f"Pedestrian instance {object_id} requires an observed point cloud "
                "for STCR consistency supervision."
            )
        
        return obj_pcd, object_type

    def apply_lidar_translation_to_b2l(self, b2l, diff_lidar_xyz):
        """
        b2l: 原来的 T_b2l (4x4)
        diff_lidar_xyz: 在 LiDAR 坐标系下的偏移，比如 [0., 5., 0.]
        """
        T_delta_inv = np.eye(4, dtype=np.float32)
        T_delta_inv[:3, 3] = -np.asarray(diff_lidar_xyz, dtype=np.float32)  

        b2l_new = T_delta_inv @ b2l  
        return b2l_new

    def disturbTranslation(self, lidar_to_world, diff_lidar_xyz):
        if diff_lidar_xyz is None:
            return lidar_to_world
        lidar_to_world_rotation = lidar_to_world[:3, :3]
        curr_trans = lidar_to_world_rotation.dot(np.transpose(diff_lidar_xyz))
        lidar_to_world[:3, 3] += np.squeeze(curr_trans)
        return lidar_to_world

    def load_pcds(self, args, frames, train_frame_times, frame_num):
        """Load selected LiDAR frames and compute their world-space bounds."""
        pcds = []  
        l2ws = []  
        count_ind = 0  
        
        for f_id, frame in enumerate(frames):
            
            if count_ind == frame_num: break

            
            if frame['log_time_stamp'] != int(train_frame_times[count_ind]): continue

            
            l2w = np.array(frame['lidar2world'])

            
            if (not self.train) and (self.diff_lidar_xyz is not None):
                l2w = self.disturbTranslation(l2w, self.diff_lidar_xyz)

            
            
            
            
            sl2w = l2w @ self.extrinsic 
            l2ws.append(sl2w)

            
            pcd_path = self.root_path + "/" + frame["path"]["pcd"]
            pcd_path = pcd_path.replace("pcds","pcds_new")

            
            pcd = np.load(pcd_path)["data"]

            
            
            pcd_world = (np.pad(pcd[...,:3], ((0,0),(0, 1)), constant_values=1) @ l2w.T)[:,:3] 

            
            aabb_min = np.min(pcd_world, axis=0)
            aabb_max = np.max(pcd_world, axis=0)

            
            self.aabb_min = np.minimum(self.aabb_min, aabb_min)
            self.aabb_max = np.maximum(self.aabb_max, aabb_max)

            
            
            vehicle_to_laser = np.linalg.inv(self.extrinsic)

            
            sensor_pcd = (np.pad(pcd[...,:3], ((0,0),(0, 1)), constant_values=1) @ vehicle_to_laser.T)[:,:3]

            
            pcd[:,:3] = sensor_pcd[:,:3]

            

            if "segment" in args.caseid:
                pcd[:, 3] /= 1.0
            elif "2013" in args.caseid:
                
                pcd[:, 3] /= 1.3
            else:
                pcd[:, 3] /= 1.0

            
            pcds.append(pcd)

            
            
            if self.judgeLoadtype(): 
                timestep = pcd_path.split('/')[-1].split('.')[0]
            else: 
                timestep = str(frame["log_time_stamp"])

            
            self.timestep_2_frameid.update({timestep : count_ind})
            
            self.frameid_2_timestep.append(timestep)
            self.global_frame_indices.append(f_id)
            
            count_ind += 1

        
        if count_ind < frame_num: raise ValueError("Missing Frame or Abnormal Loading.")

        
        return pcds, l2ws
        
    def judgeLoadtype(self):
        dynamic_path = os.path.join(self.root_path, "temp", self.case, "occ/preproc/dynamic/objects")
        if not os.path.exists(dynamic_path):
            return False
        first_obj = os.listdir(dynamic_path)[0]
        for file in os.listdir(os.path.join(dynamic_path, first_obj)):
            base_name, extension = os.path.splitext(file)
            if not base_name.isdigit():
                
                continue  
            if extension.lower() == '.pcd':
                if int(base_name) <= 200:
                    return True
                else:
                    return False
        return False

        
    def load_rangeview(self,H_lidar,W_lidar):
        '''
        将逐帧的 LiDAR 点云转换为 range-view 表示。

        参数：
            H_lidar: LiDAR 垂直方向分辨率（beam 数，对应图像高度 H）
            W_lidar: LiDAR 水平方向 分辨率（方位角离散数，对应图像宽度 W）

        返回：
            range_views: 长度为 max_frame_num 的列表，每个元素是 [H, W, 3] 的 range-view 图像，
                         通道顺序为 [ray_return, intensity, depth]
                         - ray_return: 1 表示有回波，0 表示射线丢失
                         - intensity: 强度，已裁剪到 [0, 1]
                         - depth: 距离 / 深度
            masks:      与每帧对应的 mask（由 lidar_to_pano_with_intensities 返回），
                         用于表示哪些像素有效 / 有点云对应
        '''
        range_views = []
        masks = []

        
        for frame_idx in tqdm(range(self.max_frame_num), desc="Building range-view", ncols=80):
            
            
            
            
            pano, intensities, mask = lidar_to_pano_with_intensities(  
                    local_points_with_intensities=self.pcds[frame_idx],  
                    lidar_H=H_lidar,
                    lidar_W=W_lidar,
                    beam_inclinations=self.beam_inclinations, 
                    max_depth=self.max_depth,  
                )
            

            range_view = np.zeros((H_lidar, W_lidar, 3))
            
            range_view[:, :, 1] = intensities
            
            range_view[:, :, 2] = pano
            
            
            
            ray_drop = np.where(range_view.reshape(-1, 3)[:, 2] <= 0.0, 0.0, 
                                1.0).reshape(H_lidar, W_lidar, 1)


            
            
            
            
            
            image_lidar = np.concatenate(
                [
                    ray_drop, 
                    np.clip(range_view[:, :, 1, None], 0, 1), 
                    range_view[:, :, 2, None] 
                ],
                axis=-1,
            )
            
            range_views.append(image_lidar)
            masks.append(mask)

        return range_views,masks

    def get_frames_nums(self):
        return self.max_frame_num

    def get_static_pcd(self):
        return self.static_pcd
    
    def get_obj_pcd(self, object_id):
        return self.obj_pcd[str(object_id)]

    def get_obj_reference_pcd(self, object_id):
        return self.obj_reference_pcd.get(str(object_id))

    def get_rangeview(self,frame_idx):
        '''
        return [H,W,3] numpy 
        '''
        return self.range_views[frame_idx]
    def get_mask(self,frame_idx):
        '''
        return [H,W,3] numpy 
        '''
        return self.masks[frame_idx]

    def getlidar2world(self):
        '''
        return list 所有帧的sensorlidar2world
        '''
        return self.l2ws
    
    def get_obj2lidar(self,occurred_frame_idx,object_id):        
        '''
        return [4,4] numpy 返回obj2lidar的矩阵
        baselidar2sensor @ obj2baselidar
        '''
        vehicle_to_laser = np.linalg.inv(self.extrinsic)
        return vehicle_to_laser @ self.obj_o2l[str(object_id)][str(occurred_frame_idx)] 
        

    def get_obj_frames(self,object_id):
        '''
        列表返回obj出现的帧
        '''
        return self.obj_frames_id[str(object_id)]

    def get_obj_global_frame_indices(self, object_id):
        return self.obj_global_frame_indices[str(object_id)]

    def get_dynamic_obj_id_list(self):
        '''
        列表返回移动的obj的id
        '''
        return self.obj_id_list

    def get_beam_inclination(self):
        return self.beam_inclinations

    def get_lidar_res(self):
        return self.W_lidar, self.H_lidar
