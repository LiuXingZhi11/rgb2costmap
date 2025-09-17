# ======================================================================
# Copyright (c) 2023 Fan Yang
# Robotic Systems Lab, ETH Zurich
# All rights reserved.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# ======================================================================
#
# Copyright (c) 2023-2025, ETH Zurich (Robotics Systems Lab)
# Author: Pascal Roth
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import os
import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.ndimage import gaussian_filter
from dataclasses import dataclass
import matplotlib.pyplot as plt

# =================================================================================
# 1. 補全缺失的配置類 (Completing the missing Config Classes)
#    我們使用 dataclass 來定義，清晰且方便
# =================================================================================
@dataclass
class GeneralCostMapConfig:
    # --- 通用地圖參數 ---
    resolution: float = 0.1         # 地圖解析度 (m/pixel)
    clear_dist: float = 1.0         # 在點雲邊界外擴展的距離 (m)
    sigma_smooth: float = 1.5       # 對最終地圖進行高斯平滑的標準差
    # --- 檔案路徑 (這裡我們直接在主函數中指定) ---
    root_path: str = "."
    ply_file: str = "point_cloud.ply"
    # --- 點雲裁剪範圍 (可選) ---
    x_max: float = None
    x_min: float = None
    y_max: float = None
    y_min: float = None

@dataclass
class TsdfCostMapConfig:
    # --- 地形分析參數 ---
    offset_z: float = 0.0           # 點雲 Z 值的全局偏移
    ground_height: float = 0.15     # 地面高度閾值 (m)
    robot_height: float = 1.5       # 機器人高度 (m)
    robot_height_factor: float = 1.2 # 機器人高度的容忍係數
    # --- 離群點過濾參數 ---
    filter_outliers: bool = True    # 是否啟用離群點過濾
    nb_neighbors: int = 20          # 統計離群點分析的鄰居數
    std_ratio: float = 2.0          # 統計離群點分析的標準差比率
    # --- 佔據圖生成參數 ---
    sigma_expand: float = 1.0       # 對障礙物/可通行區域進行高斯擴展的標準差
    free_space_threshold: float = 0.5 # 可通行空間的二值化閾值
    obstacle_threshold: float = 0.2   # 障礙物空間的二值化閾值


# =================================================================================
# 2. 你提供的 TsdfCostMap 類 (Your provided TsdfCostMap Class)
#    (無需修改)
# =================================================================================
class TsdfCostMap:
    """
    Cost Map based on geometric information
    """

    def __init__(self, cfg_general: GeneralCostMapConfig, cfg_tsdf: TsdfCostMapConfig):
        self._cfg_general = cfg_general
        self._cfg_tsdf = cfg_tsdf
        # set init flag
        self.is_map_ready = False
        # init point clouds
        self.obs_pcd = o3d.geometry.PointCloud()
        self.free_pcd = o3d.geometry.PointCloud()
        return

    def UpdatePCDwithPs(self, P_obs, P_free, is_downsample=False):
        self.obs_pcd.points = o3d.utility.Vector3dVector(P_obs)
        self.free_pcd.points = o3d.utility.Vector3dVector(P_free)
        if is_downsample:
            self.obs_pcd = self.obs_pcd.voxel_down_sample(self._cfg_general.resolution)
            self.free_pcd = self.free_pcd.voxel_down_sample(self._cfg_general.resolution * 0.85)

        self.obs_points = np.asarray(self.obs_pcd.points)
        self.free_points = np.asarray(self.free_pcd.points)
        print(f"點雲更新完成 -> 障礙物點: {self.obs_points.shape[0]}, 可通行點: {self.free_points.shape[0]}")

    def ReadAndProcessPcd(self, pcd_file_path: str):
        """整合了讀取和處理 .pcd 檔案的流程"""
        print(f"正在從 {pcd_file_path} 讀取點雲...")
        pcd_load = o3d.io.read_point_cloud(pcd_file_path)
        if not pcd_load.has_points():
            raise ValueError("點雲檔案為空或讀取失敗。")
        
        print("1. 正在進行地形分析...")
        obs_p, free_p = self.TerrainAnalysis(np.asarray(pcd_load.points))
        self.UpdatePCDwithPs(obs_p, free_p, is_downsample=True)
        
        if self._cfg_tsdf.filter_outliers:
            print("2. 正在過濾離群點...")
            obs_p = self.FilterCloud(self.obs_points)
            free_p = self.FilterCloud(self.free_points, outlier_filter=False) # 通常不對地面點進行離群過濾
            self.UpdatePCDwithPs(obs_p, free_p)

        print("3. 正在更新地圖邊界參數...")
        self.UpdateMapParams()
        return

    # 替換掉原有的 TerrainAnalysis 函數
    def TerrainAnalysis(self, input_points):
        obs_points = []
        free_points = []
        # naive approach with z values
        for p in input_points:
            p_height = p[2] + self._cfg_tsdf.offset_z
            if (p_height > self._cfg_tsdf.ground_height * 1.2) and (
                p_height < self._cfg_tsdf.robot_height * self._cfg_tsdf.robot_height_factor
            ):  # remove ground and ceiling
                obs_points.append(p)
            elif p_height < self._cfg_tsdf.ground_height and p_height > -self._cfg_tsdf.ground_height:
                free_points.append(p)

        # 將Python列表轉換為Numpy陣列
        obs_p_np = np.array(obs_points)
        free_p_np = np.array(free_points)
        
        # --- 關鍵修正 ---
        # 確保即使陣列為空，其形狀也是 (0, 3) 而不是 (0,)
        if obs_p_np.ndim == 1 and obs_p_np.shape[0] == 0:
            obs_p_np = np.empty((0, 3), dtype=np.float64)
            
        if free_p_np.ndim == 1 and free_p_np.shape[0] == 0:
            free_p_np = np.empty((0, 3), dtype=np.float64)

        return obs_p_np, free_p_np

    def UpdateMapParams(self):
        if self.obs_points.shape[0] == 0:
            print("警告: 沒有有效的障礙物點來初始化地圖邊界。")
            # 即使沒有障礙物，也基於可通行點創建一個空的costmap
            if self.free_points.shape[0] == 0:
                print("錯誤: 障礙物點和可通行點均為空。")
                return
            points_for_bounds = self.free_points
        else:
            points_for_bounds = self.obs_points

        max_x, max_y, _ = np.amax(points_for_bounds, axis=0)[:3] + self._cfg_general.clear_dist
        min_x, min_y, _ = np.amin(points_for_bounds, axis=0)[:3] - self._cfg_general.clear_dist

        self.num_x = np.ceil((max_x - min_x) / self._cfg_general.resolution / 10).astype(int) * 10
        self.num_y = np.ceil((max_y - min_y) / self._cfg_general.resolution / 10).astype(int) * 10
        self.start_x = (max_x + min_x) / 2.0 - self.num_x / 2.0 * self._cfg_general.resolution
        self.start_y = (max_y + min_y) / 2.0 - self.num_y / 2.0 * self._cfg_general.resolution

        print(f"地圖參數初始化完成，尺寸: {self.num_x} x {self.num_y}")
        self.is_map_ready = True

    def CreateTSDFMap(self):
        if not self.is_map_ready:
            raise ValueError("創建TSDF地圖失敗，地圖未初始化。")
        free_map = np.ones([self.num_x, self.num_y])
        obs_map = np.zeros([self.num_x, self.num_y])
        free_I = self.IndexArrayOfPs(self.free_points)
        obs_I = self.IndexArrayOfPs(self.obs_points)
        
        # 創建佔據圖
        obs_map[obs_I[:, 0], obs_I[:, 1]] = 1.0
        obs_map = gaussian_filter(obs_map, sigma=self._cfg_tsdf.sigma_expand)
        
        free_map[free_I[:, 0], free_I[:, 1]] = 0.0
        free_map = gaussian_filter(free_map, sigma=self._cfg_tsdf.sigma_expand)
        free_map[free_map < self._cfg_tsdf.free_space_threshold] = 0
        
        # 合併障礙物
        free_map[obs_map > self._cfg_tsdf.obstacle_threshold] = 1.0

        print("佔據圖生成完成。")
        # 距離變換
        tsdf_array = ndimage.distance_transform_edt(free_map)
        tsdf_array[tsdf_array > 0.0] = np.log(tsdf_array[tsdf_array > 0.0] + math.e)
        tsdf_array = gaussian_filter(tsdf_array, sigma=self._cfg_general.sigma_smooth)

        viz_points = np.concatenate((self.obs_points, self.free_points), axis=0)

        ground_array = np.ones([self.num_x, self.num_y]) * 0.0
        return [tsdf_array, viz_points, ground_array], [
            float(self.start_x),
            float(self.start_y),
        ]

    def IndexArrayOfPs(self, points):
        if points.shape[0] == 0:
            return np.empty((0, 2), dtype=int)
        indexes = points[:, :2] - np.array([self.start_x, self.start_y])
        indexes = (np.round(indexes / self._cfg_general.resolution)).astype(int)
        # 邊界檢查
        indexes[:, 0] = np.clip(indexes[:, 0], 0, self.num_x - 1)
        indexes[:, 1] = np.clip(indexes[:, 1], 0, self.num_y - 1)
        return indexes

    def FilterCloud(self, points, outlier_filter=True):
        if points.shape[0] == 0:
            return points
        # 此處省略了原代碼的裁剪部分，因為我們直接處理整個點雲
        if outlier_filter:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            cl, _ = pcd.remove_statistical_outlier(
                nb_neighbors=self._cfg_tsdf.nb_neighbors,
                std_ratio=self._cfg_tsdf.std_ratio,
            )
            points = np.asarray(cl.points)
        return points

# =================================================================================
# 3. 主調用函數 (Main Calling Function)
# =================================================================================
if __name__ == "__main__":
    # --- 使用者需要修改的區域 ---
    # 請將此路徑修改為你的 .pcd 檔案的絕對或相對路徑
    pcd_file_path = "./vis_pointcloud/0.pcd" 
    # --- 結束修改區域 ---

    if not os.path.exists(pcd_file_path):
        print(f"錯誤: 找不到指定的點雲檔案 '{pcd_file_path}'")
        print("請確保路徑正確。")
    else:
        # 1. 設定參數
        print("--- 步驟 1: 設定參數 ---")
        cfg_general = GeneralCostMapConfig()
        cfg_tsdf = TsdfCostMapConfig()
        # 你可以在這裡微調參數, 例如:
        # cfg_general.resolution = 0.05
        # cfg_tsdf.ground_height = 0.1
        
        # 2. 實例化地圖物件
        print("\n--- 步驟 2: 實例化 TsdfCostMap 物件 ---")
        cost_map_generator = TsdfCostMap(cfg_general, cfg_tsdf)
        
        # 3. 讀取並處理點雲
        print(f"\n--- 步驟 3: 讀取與處理點雲 ---")
        cost_map_generator.ReadAndProcessPcd(pcd_file_path)
        
        # 4. 創建 TSDF 地圖
        print("\n--- 步驟 4: 創建 TSDF 代價地圖 ---")
        map_data, map_origin = cost_map_generator.CreateTSDFMap()
        
        # 提取最終的 costmap
        # map_data 是一個列表: [tsdf_array, viz_points, ground_array]
        final_costmap = map_data[0]
        
        print("\n--- 步驟 5: 地圖生成完畢，正在顯示結果 ---")
        
        # 5. 可視化結果
        plt.figure(figsize=(8, 8))
        plt.imshow(final_costmap.T, cmap='jet', origin='lower')
        plt.title("生成的 TSDF Costmap")
        plt.xlabel(f"X (解析度: {cfg_general.resolution} m/pixel)")
        plt.ylabel(f"Y (解析度: {cfg_general.resolution} m/pixel)")
        plt.colorbar(label="Cost Value (Log Distance)")
        plt.show()

        # 你可以將 costmap 保存起來，用於後續的負樣本挖掘
        # np.save("generated_costmap.npy", final_costmap)
        print("\n--- 流程結束 ---")