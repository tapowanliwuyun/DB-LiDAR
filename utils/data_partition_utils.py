import os
import sys
import pickle
import math
import json
import numpy as np
from collections import OrderedDict


def getInfo(args):
    """
    getInfo(args) 的作用是：

        1.从 source_path/meta_infos/{caseid}.pkl 里读取 meta 信息；
        2.遍历所有帧，取出每帧的 lidar_to_world 位姿；
        3.统计整条 log 在 XY 平面上的边界框 [min_x, min_y, max_x, max_y]；
        4.构建一个字典 time_with_pose：{时间戳: (x, y)}；
        5.返回 time_with_pose 和边界框。
    """
    pkl_file_name = args.caseid + ".pkl"
    meta_file = os.path.join(args.source_path, "meta_infos", pkl_file_name)
    meta_info = pickle.load(open(meta_file, "rb"))
    print("Total frame number: ", len(meta_info["frames"]))
    
    max_x = -sys.maxsize
    max_y = -sys.maxsize
    min_x = sys.maxsize
    min_y = sys.maxsize
    time_with_pose = {}
    for idx, info in enumerate(meta_info["frames"]):
        
        
        if 'optimized_pose' in info: 
            lidar_to_world = info["optimized_pose"] 
        else: 
            lidar_to_world = info["lidar2world"] 
        min_x = min(min_x, float(lidar_to_world[0, 3]))
        min_y = min(min_y, float(lidar_to_world[1, 3]))
        max_x = max(max_x, float(lidar_to_world[0, 3]))
        max_y = max(max_y, float(lidar_to_world[1, 3]))
        time_with_pose[info["log_time_stamp"]] = (float(lidar_to_world[0, 3]), float(lidar_to_world[1, 3]))

    min_x = math.floor(min_x)
    min_y = math.floor(min_y)
    max_x = math.ceil(max_x)
    max_y = math.ceil(max_y)
    print("Delta x: ", max_x - min_x)
    print("Delta y: ", max_y - min_y)
    
    return time_with_pose, min_x, min_y, max_x, max_y

def _safe_sort_key(x):
    try:
        return int(x)
    except Exception:
        try:
            return float(x)
        except Exception:
            return str(x)

def dataPartition_50(args):
    """
    简化：按时间顺序每隔 N 帧一个 block（默认 50），但 block_id_with_rect 对每个 block 真实计算。
    - block_time_without_extend: 每块严格 N 帧（渲染用）
    - block_time_with_extend:   可选用扩张矩形从全局再捞帧（训练用，产生重叠）
    """
    if not args.caseid or args.caseid in {"None", "Nothing"}:
        raise ValueError("A dataset case ID is required for frame partitioning.")

    
    time_block_size = getattr(args, "time_block_size", 50)     
    expand_size = getattr(args, "expand_size", 10)             
    enable_train_extend = getattr(args, "enable_train_extend", True)

    time_with_pose, min_x, min_y, max_x, max_y = getInfo(args)

    
    timestamps = sorted(list(time_with_pose.keys()), key=_safe_sort_key)

    
    block_time_without_extend = OrderedDict()
    block_id_with_rect = {}
    block_id_with_extend_rect = {}

    num_blocks = 0
    for i in range(0, len(timestamps), time_block_size):
        ts_chunk = timestamps[i:i + time_block_size]
        if len(ts_chunk) == 0:
            continue

        
        xs, ys = [], []
        for t in ts_chunk:
            pos = time_with_pose[t]
            xs.append(float(pos[0]))
            ys.append(float(pos[1]))

        bx0_f, by0_f, bx1_f, by1_f = min(xs), min(ys), max(xs), max(ys)

        bx0 = int(math.floor(bx0_f))
        by0 = int(math.floor(by0_f))
        bx1 = int(math.ceil(bx1_f))
        by1 = int(math.ceil(by1_f))

        block_time_without_extend[num_blocks] = ts_chunk
        block_id_with_rect[num_blocks] = [bx0, by0, bx1, by1]
        block_id_with_extend_rect[num_blocks] = [bx0 - expand_size, by0 - expand_size,
                                                 bx1 + expand_size, by1 + expand_size]
        num_blocks += 1

    
    if enable_train_extend:
        
        all_ts = timestamps
        all_xy = np.array([[float(time_with_pose[t][0]), float(time_with_pose[t][1])] for t in all_ts],
                          dtype=np.float32)
        all_x = all_xy[:, 0]
        all_y = all_xy[:, 1]

        block_time_with_extend = OrderedDict()
        for bid, rect in block_id_with_extend_rect.items():
            x0, y0, x1, y1 = rect
            mask = (all_x > x0) & (all_x < x1) & (all_y > y0) & (all_y < y1)
            
            ts_list = [all_ts[k] for k in np.nonzero(mask)[0].tolist()]
            block_time_with_extend[bid] = ts_list
    else:
        
        block_time_with_extend = block_time_without_extend

    
    block_height = 1  

    block_info = {
        "block_time_with_extend": block_time_with_extend,
        "block_time_without_extend": block_time_without_extend,
        "block_id_with_rect": block_id_with_rect,
        "block_height": block_height,
        "time_block_size": time_block_size,
        "expand_size": expand_size,
        "enable_train_extend": enable_train_extend,
    }

    block_info_json = os.path.join(args.model_path, "block_info.json")
    with open(block_info_json, "w", encoding="utf-8") as f:
        json.dump(block_info, f, ensure_ascii=False, indent=4)

    return block_time_with_extend, block_time_without_extend
