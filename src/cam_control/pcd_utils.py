import numpy as np
import open3d as o3d
from typing import Optional, Dict, Tuple, List


def mesh_to_pcd(stl_path, n_points=20000):

    mesh = o3d.io.read_triangle_mesh(stl_path)
    mesh.compute_vertex_normals()
    # mm -> m
    mesh.scale(0.001, center=(0, 0, 0))
    model_pcd = mesh.sample_points_uniformly(number_of_points=n_points)
    return mesh, model_pcd

def estimate_pose_by_icp(
    target_points,
    stl_path="./cup.stl",
    voxel_size=0.005,
    init_T=None,
    visualize=True,
):
    """
    将 cup.stl 配准到相机采集的目标点云上，并返回 STL 在相机坐标系下的姿态 T_cam_cup

    target_points: 实测杯子点云, shape=(N, 3)
    stl_path: cup.stl 路径
    voxel_size: ICP 下采样尺寸，单位 m
    init_T: 初始位姿，None 时用中心对齐
    """

    # 1. 目标点云：RealSense 采集到的杯子点云
    target_pcd = o3d.geometry.PointCloud()
    target_pcd.points = o3d.utility.Vector3dVector(target_points)

    # 2. STL 采样成模型点云
    mesh, source_pcd = mesh_to_pcd(stl_path, n_points=30000)

    # 3. 下采样
    source_down = source_pcd.voxel_down_sample(voxel_size)
    target_down = target_pcd.voxel_down_sample(voxel_size)

    # 4. 法向估计，point-to-plane ICP 需要
    radius_normal = voxel_size * 3
    source_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_normal,
            max_nn=30
        )
    )
    target_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius_normal,
            max_nn=30
        )
    )

    # 5. 如果没有初值，先做中心对齐
    if init_T is None:
        source_center = np.asarray(source_down.get_center())
        target_center = np.asarray(target_down.get_center())

        init_T = np.eye(4)
        init_T[:3, 3] = target_center - source_center

    # 6. ICP 精配准
    threshold = voxel_size * 5

    reg = o3d.pipelines.registration.registration_icp(
        source_down,
        target_down,
        threshold,
        init_T,
        o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )

    print("fitness:", reg.fitness)
    print("rmse:", reg.inlier_rmse)
    print(reg.transformation)
    T_cam_cup = reg.transformation
    # T_cam_cup = init_T
    if visualize:
        source_vis = source_pcd.voxel_down_sample(voxel_size)
        source_vis.paint_uniform_color([1, 0, 0])   # STL模型：红色
        target_vis = target_pcd.voxel_down_sample(voxel_size)
        target_vis.paint_uniform_color([0, 1, 0])   # 实测点云：绿色

        source_vis.transform(T_cam_cup)

        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.05,
            origin=T_cam_cup[:3, 3]
        )
        frame.rotate(T_cam_cup[:3, :3], center=T_cam_cup[:3, 3])

        o3d.visualization.draw_geometries([
            target_vis,
            source_vis,
            frame
        ])

    return T_cam_cup, reg

def depth_to_pointcloud(
    depth: np.ndarray,
    intr: np.ndarray,
    color: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:

    depth = depth.astype(np.float32)
    intr = intr.astype(np.float32)

    H, W = depth.shape
    K_inv = np.linalg.inv(intr)

    uu, vv = np.meshgrid(
        np.arange(W, dtype=np.float32),
        np.arange(H, dtype=np.float32),
        indexing="xy",
    )

    pixel_coords = np.stack(
        [uu, vv, np.ones_like(uu, dtype=np.float32)],
        axis=-1,
    )  # [H, W, 3]

    camera_dirs = pixel_coords @ K_inv.T  # [H, W, 3]
    points = camera_dirs * depth[..., None]  # [H, W, 3]
    points = points.reshape(-1, 3).astype(np.float32)

    colors = None
    if color is not None:
        colors = color.reshape(-1, 3)

    return points, colors


def transform_to_world(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    transform: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:

    if transform is None:
        return points, colors

    T = transform.astype(np.float32)

    ones = np.ones((points.shape[0], 1), dtype=np.float32)
    pts_homo = np.concatenate([points, ones], axis=1)  # [N, 4]

    pts_world = (T @ pts_homo.T).T[:, :3]

    return pts_world.astype(np.float32), colors


def apply_valid_mask(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    min_depth: float = 0.1,
    max_depth: float = 5.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:

    z = points[:, 2]

    valid = (
        np.isfinite(points).all(axis=1)
        & (z > min_depth)
        & (z < max_depth)
    )

    points = points[valid]

    if colors is not None:
        colors = colors[valid]

    return points, colors


def workspace_crop(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    bound: List[float],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:

    x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = bound

    mask = (
        (points[:, 0] > x_lo) & (points[:, 0] < x_hi)
        & (points[:, 1] > y_lo) & (points[:, 1] < y_hi)
        & (points[:, 2] > z_lo) & (points[:, 2] < z_hi)
    )

    points = points[mask]

    if colors is not None:
        colors = colors[mask]

    return points, colors


def random_downsample(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    npoints: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:

    N = points.shape[0]

    if N == 0:
        raise ValueError("No valid points left after filtering.")

    if N >= npoints:
        idx = np.random.choice(N, npoints, replace=False)
    else:
        idx = np.random.choice(N, npoints, replace=True)

    points = points[idx]

    if colors is not None:
        colors = colors[idx]

    return points, colors


def get_pointcloud(
    depth: np.ndarray,
    intr: np.ndarray,
    color: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    *,
    bound: Optional[List[float]] = None,
    npoints: int = 1024,
    min_depth: float = 0.1,
    max_depth: float = 5.0,
    transform: Optional[np.ndarray] = None,
) -> Dict[str, Optional[np.ndarray]]:

    points, colors = depth_to_pointcloud(depth, intr, color)

    # 可选二维 mask 过滤
    if mask is not None:
        assert mask.shape == depth.shape, \
            f"mask shape {mask.shape} must be same as depth shape {depth.shape}"

        mask = mask > 0          # uint8 0/255 -> bool
        mask = mask.reshape(-1)  # (H, W) -> (H*W,)

        points = points[mask]

        if colors is not None:
            colors = colors[mask]

    points, colors = apply_valid_mask(
        points,
        colors,
        min_depth=min_depth,
        max_depth=max_depth,
    )

    points, colors = transform_to_world(points, colors, transform)

    if bound is not None:
        points, colors = workspace_crop(points, colors, bound)

    points, colors = random_downsample(points, colors, npoints)

    result = {
        "pos": points.astype(np.float32),
        "color": colors.astype(np.uint8) if colors is not None else None,
    }

    return result

def compute_obb(points):
    """
    根据点云计算有向包络盒 OBB
    返回:
        obb: Open3D OrientedBoundingBox
        obb_param: 可用于姿态估计的参数
    """
    points = np.asarray(points)

    pcd_tmp = o3d.geometry.PointCloud()
    pcd_tmp.points = o3d.utility.Vector3dVector(points)

    obb = pcd_tmp.get_oriented_bounding_box()
    obb.color = (1, 0, 0)

    return obb

def vis_point_cloud(
    points: np.ndarray,
    colors: Optional[np.ndarray] = None,
    voxel_size: Optional[float] = None,
) -> None:
    """
    可视化点云。

    points:
        (N, 3) 点坐标
        或 (N, 6) 点坐标 + RGB 颜色

    colors:
        可选，(N, 3) RGB 颜色
        支持 0~255 或 0~1
    """

    assert points.ndim == 2 and points.shape[1] in [3, 6], \
        "points should be (N, 3) or (N, 6)"

    point_size = 5
    frame_size = 0.1
    window_name = "pcd viewer"
    is_centered = False

    points = np.asarray(points)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])

    # 优先使用单独传入的 colors
    if colors is not None:
        colors = np.asarray(colors).astype(np.float32)

        assert colors.ndim == 2 and colors.shape[1] == 3, \
            "colors should be (N, 3)"
        assert colors.shape[0] == points.shape[0], \
            "colors and points should have the same number of points"

        if colors.max() > 1.0:
            colors = colors / 255.0

        colors = np.clip(colors, 0.0, 1.0)
        pcd.colors = o3d.utility.Vector3dVector(colors)

    # 如果没有单独传 colors，则兼容 points = (N, 6)
    elif points.shape[1] == 6:
        colors = points[:, 3:].astype(np.float32)

        if colors.max() > 1.0:
            colors = colors / 255.0

        colors = np.clip(colors, 0.0, 1.0)
        pcd.colors = o3d.utility.Vector3dVector(colors)

    if voxel_size is not None:
        pcd = pcd.voxel_down_sample(voxel_size)

    if is_centered:
        pcd.translate(-pcd.get_center())

    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=frame_size)

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name)

    vis.add_geometry(pcd)
    vis.add_geometry(frame)

    opt = vis.get_render_option()
    opt.point_size = point_size

    vis.run()
    vis.destroy_window()

def vis_point_cloud_with_obb(points, colors=None, obb=None):
    """
    可视化点云 + 外部传入的 OBB
    """
    points = np.asarray(points)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if colors is not None:
        colors = np.asarray(colors)
        if colors.max() > 1.0:
            colors = colors / 255.0
        pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0, 1))

    geoms = [pcd]
    if obb is not None:
        obb.color = (1, 0, 0)
        geoms.append(obb)

    o3d.visualization.draw_geometries(geoms)