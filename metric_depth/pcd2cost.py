import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

# --- 1. 參數配置 ---
# 你需要根據你的機器人和環境進行修改
# ==================================================
# Costmap 配置
GRID_RESOLUTION = 0.05  # 每個柵格代表的物理尺寸 (米)
GRID_WIDTH_M = 20       # Costmap 寬度 (米)，對應機器人 Y 軸
GRID_HEIGHT_M = 20      # Costmap 高度 (米)，對應機器人 X 軸 (前進方向)
GRID_ORIGIN_X_M = -10   # Costmap 原點 Y 坐標 (米)
GRID_ORIGIN_Z_M = 0     # Costmap 原點 X 坐標 (米)

# 點雲濾波配置
# 重要：這裡的坐標軸假設你的點雲已經處於機器人坐標系中
# 常見的機器人坐標系：X 軸向前, Y 軸向左, Z 軸向上
HEIGHT_MIN_Z = 0.05   # 過濾掉地面點 (高於地面 5cm)
HEIGHT_MAX_Z = 1.5    # 過濾掉過高的點 (低於 1.5m)

# 膨脹層配置
INFLATION_RADIUS_M = 0.2 # 障礙物膨脹半徑 (米), 應略大於機器人半徑
# ==================================================


def project_pcd_to_occupancy_grid(pcd: o3d.geometry.PointCloud):
    """將點雲投影到 2D 佔據柵格圖"""
    
    # 計算柵格圖的尺寸 (像素)
    grid_width_px = int(GRID_WIDTH_M / GRID_RESOLUTION)
    grid_height_px = int(GRID_HEIGHT_M / GRID_RESOLUTION)
    
    occupancy_grid = np.zeros((grid_height_px, grid_width_px), dtype=np.uint8)
    
    # 將點雲轉換為 numpy 陣列以便高效處理
    points = np.asarray(pcd.points)
    print(points.shape)
    print(np.min(points[:,0]),np.max(points[:,0]))
    print(np.min(points[:,1]),np.max(points[:,1]))
    print(np.min(points[:,2]),np.max(points[:,2]))
    # --- 關鍵步驟: 高度濾波 ---
    # 在機器人坐標系下 (X向前, Z向上), Z 是高度
    height_filtered_points = points[
        (points[:, 2] > HEIGHT_MIN_Z) & (points[:, 2] < HEIGHT_MAX_Z)
    ]
    
    if height_filtered_points.shape[0] == 0:
        print("警告: 高度濾波後沒有剩餘點。請檢查 HEIGHT_MIN_Z/HEIGHT_MAX_Z 參數或點雲坐標系。")
        return occupancy_grid
    
    # --- 關鍵步驟: 3D到2D柵格索引的轉換 ---
    # 機器人前進方向 (X) 對應柵格的行 (u)
    # 機器人左側方向 (Y) 對應柵格的列 (v)
    u = ((height_filtered_points[:, 0] - GRID_ORIGIN_Z_M) / GRID_RESOLUTION).astype(int)
    v = ((height_filtered_points[:, 1] - GRID_ORIGIN_X_M) / GRID_RESOLUTION).astype(int)
    print(np.min(u),np.max(u))
    print(np.min(v),np.max(v))
    # 過濾掉超出柵格範圍的點
    valid_indices = (u >= 0) & (u < grid_height_px) & (v >= 0) & (v < grid_width_px)
    print(grid_height_px,grid_width_px)
    u_valid = u[valid_indices]
    v_valid = v[valid_indices]
    print(u_valid,v_valid)
    # 在佔據柵格圖中標記障礙物
    # 陣列索引是 (行, 列)，即 (u, v)
    occupancy_grid[u_valid, v_valid] = 255 # 255 代表障礙物
    occupancy_grid[u, v] = 255 # 255 代表障礙物
    
    return occupancy_grid

def inflate_to_costmap(occupancy_grid):
    """將佔據圖膨脹為代價地圖"""
    
    # --- 關鍵步驟: 距離變換 ---
    # distance_transform_edt 計算每個非障礙物像素到最近障礙物像素的歐氏距離
    distances = distance_transform_edt(occupancy_grid == 0)
    
    inflation_radius_px = INFLATION_RADIUS_M / GRID_RESOLUTION
    
    costmap = np.zeros_like(distances, dtype=np.float32)
    
    # 標記致命障礙物 (距離為 0)
    costmap[distances == 0] = 255.0
    
    # 計算膨脹區域內的代價值
    mask = (distances > 0) & (distances <= inflation_radius_px)
    
    # 代價值公式：離障礙物越近，代價值越高
    costmap[mask] = 254.0 * (1.0 - (distances[mask] / inflation_radius_px))
    
    return costmap.astype(np.uint8)

def main():
    # --- 請替換為你的 PCD 檔案路徑 ---
    pcd_file = "./vis_pointcloud/2.pcd"
    transform_matrix = np.array([[0., 0., 1., 0.],
                                 [-1., 0., 0., 0.],
                                 [0., -1., 0., 0.],
                                 [0., 0., 0., 1.]])
    
    # 1. 讀取點雲
    print(f"1. 正在從 '{pcd_file}' 讀取點雲...")
    try:
        pcd = o3d.io.read_point_cloud(pcd_file)
        
        if not pcd.has_points():
            raise ValueError("點雲檔案為空或無法讀取。")
        pcd.transform(transform_matrix)
    except (Exception, ValueError) as e:
        print(f"錯誤: {e}")
        print("請確保路徑正確且檔案格式有效。")
        return
        
    print(f"點雲讀取成功，包含 {len(pcd.points)} 個點。")
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])

    # 可视化变换后的点云和坐标轴
    # 您会看到点云的分布现在是Z轴（蓝色）向上
    o3d.visualization.draw_geometries([pcd, coordinate_frame])
    # 可選：可視化原始點雲
    # print("正在顯示原始點雲，關閉視窗後繼續...")
    # o3d.visualization.draw_geometries([pcd])
    
    # 2. 投影到佔據柵格圖
    print("2. 正在將點雲投影到 2D 佔據柵格圖...")
    occupancy_grid = project_pcd_to_occupancy_grid(pcd)
    print("佔據圖生成成功。")
    
    # 3. 膨脹為代價地圖
    print("3. 正在將佔據圖膨脹為 Costmap...")
    costmap = inflate_to_costmap(occupancy_grid)
    print("Costmap 生成成功。")

    # --- 4. 可視化結果 ---
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    # 使用 'lower' 原點使 Y 軸向上，更直觀
    plt.imshow(occupancy_grid, cmap='gray', origin='lower')
    plt.title("2D 佔據柵格圖 (Occupancy Grid)")
    plt.xlabel(f"寬度 (每格 {GRID_RESOLUTION}m)")
    plt.ylabel(f"深度 (每格 {GRID_RESOLUTION}m)")

    plt.subplot(1, 2, 2)
    plt.imshow(costmap, cmap='jet', origin='lower')
    plt.title("2D 代價地圖 (Costmap)")
    plt.xlabel(f"寬度 (每格 {GRID_RESOLUTION}m)")
    plt.ylabel(f"深度 (每格 {GRID_RESOLUTION}m)")
    plt.colorbar(label="Cost Value")
    
    plt.tight_layout()
    plt.show()

    # 你可以將 costmap 保存，用於後續的負樣本挖掘
    # np.save("costmap_from_pcd.npy", costmap)

if __name__ == "__main__":
    main()