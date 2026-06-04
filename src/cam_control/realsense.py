import time
import os
import argparse
from typing import Optional, Tuple, Dict, List

import cv2
import numpy as np
import pyrealsense2 as rs

from pcd_utils import get_pointcloud
from pcd_utils import vis_point_cloud
# from cam_control.pcd_utils import get_pointcloud
# from cam_control.pcd_utils import vis_point_cloud



class RealSense:
    def __init__(
        self,
        serial: str,
        depth_resolution: Tuple[int, int] = (1280, 720),
        color_resolution: Tuple[int, int] = (1280, 720),
        fps: int = 30,
        depth_hole_filling: bool = False,
        pose: Optional[np.ndarray] = None,   # camera -> world, 4x4
    ):
        self.serial = serial
        self.depth_resolution = depth_resolution
        self.color_resolution = color_resolution
        self.fps = fps
        self.depth_hole_filling = depth_hole_filling
        self.pose = pose

        self.pipeline: Optional[rs.pipeline] = None
        self.config: Optional[rs.config] = None
        self.aligner: Optional[rs.align] = None
        self.hole_filling = None

        self.depth_scale: Optional[float] = None
        self.intrinsics: Optional[np.ndarray] = None          # depth intrinsics
        self.color_intrinsics: Optional[np.ndarray] = None    # color intrinsics

    def start(self) -> None:
        if self.pipeline is not None:
            return

        dw, dh = self.depth_resolution
        cw, ch = self.color_resolution

        self.config = rs.config()
        self.config.enable_device(self.serial)
        self.config.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, self.fps)
        self.config.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, self.fps)

        self.pipeline = rs.pipeline()

        try:
            self.config.resolve(rs.pipeline_wrapper(self.pipeline))
        except RuntimeError as e:
            raise RuntimeError(
                "Failed to resolve RealSense stream config. "
                f"serial={self.serial}, "
                f"depth={dw}x{dh}@{self.fps}, "
                f"color={cw}x{ch}@{self.fps}"
            ) from e

        self.profile = self.pipeline.start(self.config)

        # Align color to the depth stream. RGB, depth, and CameraInfo are
        # published in depth pixel coordinates by realsense_node.py.
        self.aligner = rs.align(rs.stream.color)
        # self.aligner = None

        if self.depth_hole_filling:
            self.hole_filling = rs.hole_filling_filter(mode=2)

        self.depth_scale = (
            self.profile.get_device()
            .first_depth_sensor()
            .get_depth_scale()
        )

        # depth intrinsics
        di = self.profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
        self.intrinsics = np.array([
            [di.fx, 0.0, di.ppx],
            [0.0, di.fy, di.ppy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # color intrinsics
        ci = self.profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.color_intrinsics = np.array([
            [ci.fx, 0.0, ci.ppx],
            [0.0, ci.fy, ci.ppy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self.color_dist_coeffs = np.array(ci.coeffs, dtype=np.float64)
        
        try:
            self.profile.get_device().first_color_sensor().set_option(
                rs.option.global_time_enabled, 1
            )
        except Exception:
            pass

        for _ in range(5):
            self.pipeline.wait_for_frames()

    def stop(self) -> None:
        if self.pipeline is not None:
            self.pipeline.stop()
            self.pipeline = None

        self.config = None
        self.aligner = None
        self.hole_filling = None
        self.depth_scale = None
        self.intrinsics = None
        self.color_intrinsics = None
        self.color_dist_coeffs = None

    def __enter__(self) -> "RealSense":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def get_frame(self, timeout_ms: int = 5000) -> Tuple[np.ndarray, np.ndarray, float]:
        if self.pipeline is None or self.aligner is None:
            raise RuntimeError("RealSense is not started")

        frameset = self.pipeline.wait_for_frames(timeout_ms)

        # depth -> color 对齐
        aligned_frameset = self.aligner.process(frameset)

        aligned_depth_frame = aligned_frameset.get_depth_frame()
        color_frame = aligned_frameset.get_color_frame()

        if not aligned_depth_frame or not color_frame:
            raise RuntimeError("Failed to get aligned depth/color frame")

        if self.hole_filling is not None:
            aligned_depth_frame = self.hole_filling.process(aligned_depth_frame)

        # 对齐后的 depth，尺寸应与 color 一致
        depth = np.asanyarray(aligned_depth_frame.get_data()).astype(np.float32)
        depth *= self.depth_scale

        color_bgr = np.asanyarray(color_frame.get_data())
        color = np.ascontiguousarray(color_bgr[..., ::-1])  # BGR -> RGB

        if depth.shape != color.shape[:2]:
            raise RuntimeError(
                f"Depth is not aligned to color: depth={depth.shape}, color={color.shape[:2]}"
            )

        timestamp = aligned_depth_frame.get_timestamp() / 1000.0
        return color, depth, timestamp
        
    def get_color_frame(self, timeout_ms: int = 5000):

        if self.pipeline is None:
            raise RuntimeError("RealSense is not started")

        frameset = self.pipeline.wait_for_frames(timeout_ms)

        color_frame = frameset.get_color_frame()
        if not color_frame:
            raise RuntimeError("Failed to get color frame")

        color_bgr = np.asanyarray(color_frame.get_data())
        color = np.ascontiguousarray(color_bgr[..., ::-1])

        timestamp = color_frame.get_timestamp() / 1000.0

        return color, timestamp

    def get_intrinsics(self) -> np.ndarray:
        if self.intrinsics is None:
            raise RuntimeError("RealSense is not started")
        return self.intrinsics.copy()

    def get_color_intrinsics(self) -> np.ndarray:
        if self.color_intrinsics is None:
            raise RuntimeError("RealSense is not started")
        return self.color_intrinsics.copy()
    
    def get_color_dist_coeffs(self) -> np.ndarray:
        if self.color_dist_coeffs is None:
            raise RuntimeError("RealSense is not started")
        return self.color_dist_coeffs.copy()
    
    def get_depth_scale(self) -> float:
        if self.depth_scale is None:
            raise RuntimeError("RealSense is not started")
        return float(self.depth_scale)

    def frames_to_pointcloud(
        self,
        color: np.ndarray,
        depth: np.ndarray,
        mask: np.ndarray,
        *,
        bound: Optional[List[float]] = None,
        npoints: int = 1024,
        min_depth: float = 0.1,
        max_depth: float = 5.0,
    ) -> Dict[str, np.ndarray]:
        return get_pointcloud(
            depth=depth,
            intr=self.get_intrinsics(),
            color=color,
            mask=mask,
            bound=bound,
            npoints=npoints,
            min_depth=min_depth,
            max_depth=max_depth,
            transform=self.pose,
        )

    def color_mask2depth_mask(
        self,
        color_mask,
        depth,
        depth_scale=1.0,
        depth_trunc=np.inf,
    ):
        depth_stream = self.profile.get_stream(rs.stream.depth)
        color_stream = self.profile.get_stream(rs.stream.color)
        depth_intrin = depth_stream.as_video_stream_profile().get_intrinsics()
        color_intrin = color_stream.as_video_stream_profile().get_intrinsics()
        depth_to_color_extrin = depth_stream.get_extrinsics_to(color_stream)

        depth_h, depth_w = depth.shape[:2]

        depth_mask = np.zeros((depth_h, depth_w), dtype=np.uint8)

        for v in range(depth_h):
            for u in range(depth_w):

                z = float(depth[v, u])

                if (
                    z <= 0
                    or not np.isfinite(z)
                    or z > depth_trunc
                ):
                    continue

                # depth像素 -> depth相机3D
                depth_point = rs.rs2_deproject_pixel_to_point(
                    depth_intrin,
                    [u, v],
                    z / depth_scale,
                )

                # depth相机 -> color相机
                color_point = rs.rs2_transform_point_to_point(
                    depth_to_color_extrin,
                    depth_point,
                )

                # color相机3D -> color像素
                color_pixel = rs.rs2_project_point_to_pixel(
                    color_intrin,
                    color_point,
                )

                cu = int(round(color_pixel[0]))
                cv = int(round(color_pixel[1]))

                # 越界检查
                if (
                    cu < 0
                    or cu >= color_mask.shape[1]
                    or cv < 0
                    or cv >= color_mask.shape[0]
                ):
                    continue

                # 查询raw RGB mask
                if color_mask[cv, cu] > 0:
                    depth_mask[v, u] = 255

        return depth_mask

    @staticmethod
    def list_cameras() -> List[Dict[str, str]]:
        ctx = rs.context()
        cameras = []
        for dev in ctx.query_devices():
            cameras.append({
                "serial": dev.get_info(rs.camera_info.serial_number),
                "name": dev.get_info(rs.camera_info.name),
                "firmware": dev.get_info(rs.camera_info.firmware_version),
            })
        return cameras


class ArucoTracker:
    def __init__(
        self,
        cam,
        marker_size=0.0982, #8*8-> 0.065 12*12->0.0982 15*15->0.1228
        aruco_dict_type=cv2.aruco.DICT_7X7_50,
        window_size=10,          # 缓存帧数
        trans_thresh=0.003,      # 平移稳定阈值 (3 mm)
        rot_thresh_deg=0.5       # 旋转稳定阈值 (0.5°)
    ):
        self.cam = cam
        self.marker_size = marker_size

        aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_type)
        params = cv2.aruco.DetectorParameters()

        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 51
        params.adaptiveThreshWinSizeStep = 4
        params.adaptiveThreshConstant = 7

        params.minMarkerPerimeterRate = 0.02
        params.maxMarkerPerimeterRate = 6.0

        params.polygonalApproxAccuracyRate = 0.03

        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 100
        params.cornerRefinementMinAccuracy = 0.0001

        params.minCornerDistanceRate = 0.02
        params.minDistanceToBorder = 1
        params.minMarkerDistanceRate = 0.02
        
        params.errorCorrectionRate = 0.9



        self.detector = cv2.aruco.ArucoDetector(aruco_dict, params)

        self.camera_matrix = cam.get_color_intrinsics()
        self.dist_coeffs = cam.get_color_dist_coeffs()
        # self.dist_coeffs = np.zeros(5, dtype=np.float64)

        # 历史缓存
        self.pose_buffer = []
        self.window_size = window_size

        self.trans_thresh = trans_thresh
        self.rot_thresh_deg = rot_thresh_deg

        self.latest_T_cam_aruco = None

    def update(self, show=True):
        color, _ = self.cam.get_color_frame()
        color_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = self.detector.detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners,
                self.marker_size,
                self.camera_matrix,
                self.dist_coeffs,
            )

            rvec = rvecs[0][0]
            tvec = tvecs[0][0]

            R, _ = cv2.Rodrigues(rvec)

            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = tvec

            # 存入缓存
            self.pose_buffer.append(T)
            if len(self.pose_buffer) > self.window_size:
                self.pose_buffer.pop(0)

            self.latest_T_cam_aruco = T

            if show:
                cv2.aruco.drawDetectedMarkers(color_bgr, corners, ids)
                cv2.drawFrameAxes(
                    color_bgr,
                    self.camera_matrix,
                    self.dist_coeffs,
                    rvec,
                    tvec,
                    self.marker_size * 0.7,
                )

        if show:
            cv2.imshow("Aruco", color_bgr)
            cv2.waitKey(1)

        return self.latest_T_cam_aruco

    def get_pose(self):
        """
        返回稳定后的平均 ArUco 位姿
        如果不稳定返回 None
        """
        if len(self.pose_buffer) < self.window_size:
            return None

        Ts = np.array(self.pose_buffer)

        # =========================
        # 平移稳定性检测
        # =========================
        t_all = Ts[:, :3, 3]
        t_std = np.std(t_all, axis=0)

        if np.max(t_std) > self.trans_thresh:
            return None

        # =========================
        # 旋转稳定性检测
        # =========================
        def rot_err(R1, R2):
            R = R1.T @ R2
            cos_theta = (np.trace(R) - 1) / 2
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        R_ref = Ts[0, :3, :3]
        rot_errors = [rot_err(R_ref, R) for R in Ts[:, :3, :3]]

        if max(rot_errors) > self.rot_thresh_deg:
            return None

        # =========================
        # 平均平移
        # =========================
        t_mean = np.mean(t_all, axis=0)

        # =========================
        # 平均旋转：SVD 投影回 SO(3)
        # =========================
        R_avg = np.mean(Ts[:, :3, :3], axis=0)
        U, _, Vt = np.linalg.svd(R_avg)
        R_mean = U @ Vt

        # 防止 det(R) = -1，保证是合法旋转矩阵
        if np.linalg.det(R_mean) < 0:
            U[:, -1] *= -1
            R_mean = U @ Vt

        # =========================
        # 构造平均位姿
        # =========================
        T_mean = np.eye(4)
        T_mean[:3, :3] = R_mean
        T_mean[:3, 3] = t_mean

        return T_mean


def _parse_resolution(text: str) -> Tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _make_depth_vis(
    depth: np.ndarray,
    min_depth: float = 0.1,
    max_depth: float = 1.5,
) -> np.ndarray:
    valid = (depth > 0.0) & np.isfinite(depth)

    depth_clip = np.clip(depth, min_depth, max_depth)
    depth_norm = (depth_clip - min_depth) / max(max_depth - min_depth, 1e-6)
    depth_u8 = (255.0 * (1.0 - depth_norm)).astype(np.uint8)

    depth_vis = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)
    depth_vis[~valid] = 0
    return depth_vis


def example(
    serial: Optional[str] = None,
    depth_resolution: Tuple[int, int] = (640, 480),
    color_resolution: Tuple[int, int] = (1280, 720),
    fps: int = 30,
    npoints: int = 1024,
    bound: Optional[List[float]] = None,
    min_depth: float = 0.1,
    max_depth: float = 1.5,
    device: str = "cpu",
    depth_hole_filling: bool = False,
) -> None:
    cams = RealSense.list_cameras()
    if not cams:
        print("[ERROR] 未检测到 RealSense 相机")
        return

    print("检测到相机:")
    for cam in cams:
        print(f"  {cam['name']:30s} SN={cam['serial']}  FW={cam['firmware']}")

    serial = serial or cams[0]["serial"]
    print(f"\n使用设备: {serial}")
    print(f"depth: {depth_resolution[0]}x{depth_resolution[1]} @ {fps}fps")
    print(f"color: {color_resolution[0]}x{color_resolution[1]} @ {fps}fps")
    print("align: color -> depth")
    print(f"npoints: {npoints}, device={device}")
    if bound is not None:
        print(f"bound: {bound}")
    print()

    with RealSense(
        serial=serial,
        depth_resolution=depth_resolution,
        color_resolution=color_resolution,
        fps=fps,
        depth_hole_filling=depth_hole_filling,
    ) as cam:
        intr = cam.get_intrinsics()
        print("depth intrinsics:")
        print(f"  {intr[0]}")
        print(f"  {intr[1]}")
        print(f"  {intr[2]}")
        print(f"  depth_scale = {cam.get_depth_scale()}")
        print()
        print("按键: q 退出, p 查看当前点云")
        print()

        try:
            while True:
                t0 = time.perf_counter()
                color, depth, ts = cam.get_frame()
                grab_ms = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                pcd = cam.frames_to_pointcloud(
                    color=color,
                    depth=depth,
                    mask=None,
                    bound=bound,
                    npoints=npoints,
                    min_depth=min_depth,
                    max_depth=max_depth,
                )
                pcd_ms = (time.perf_counter() - t1) * 1000.0

                # num_points = int(pcd["pos"].shape[0])
                num_points  = 0
                color_bgr = np.ascontiguousarray(color[..., ::-1])
                depth_vis = _make_depth_vis(depth, min_depth=min_depth, max_depth=max_depth)

                panel = np.concatenate([color_bgr, depth_vis], axis=1)
                panel = np.ascontiguousarray(panel)

                cv2.putText(
                    panel,
                    f"ts={ts:.3f}s  grab={grab_ms:.1f}ms  pcd={pcd_ms:.1f}ms",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    panel,
                    f"aligned_to_depth  points={num_points}  device={device}",
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("RealSense | RGB(left) Depth(right)", panel)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("p"):
                    if vis_point_cloud is None:
                        print("[WARN] vis_point_cloud 不可用")
                    else:
                        pcd_points = _to_numpy(pcd["pos"])
                        pcd_color = _to_numpy(pcd["color"])
                        print(f"Visualizing point cloud with {pcd_points.shape[0]} points...")
                        vis_point_cloud(pcd_points, pcd_color, voxel_size=None)
                if key == ord("s"):
                    save_dir = "saved_images"
                    color, _ = cam.get_color_frame()
                    os.makedirs(save_dir, exist_ok=True)
                    color_path = os.path.join(save_dir, f"test.png")
                    # color 是 RGB，需要转 BGR 才能用 cv2.imwrite 正确保存
                    cv2.imwrite(color_path, color[..., ::-1])
                    print(f"[INFO] RGB image saved to: {color_path}")
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RealSense RGBD example (color aligned to depth)")
    parser.add_argument("--serial", type=str, default=None, help="相机序列号")
    parser.add_argument("--fps", type=int, default=30, help="帧率")
    parser.add_argument("--depth-res", type=str, default="640x480", help="深度分辨率 WxH")
    parser.add_argument("--color-res", type=str, default="1280x720", help="彩色分辨率 WxH")
    parser.add_argument("--npoints", type=int, default=16384, help="点云下采样点数")
    parser.add_argument("--device", type=str, default="cpu", help="pointcloud device")
    parser.add_argument("--hole-filling", action="store_true", help="启用 depth hole filling")
    parser.add_argument(
        "--bound",
        type=float,
        nargs=6,
        default=None,
        help="workspace crop: x_min x_max y_min y_max z_min z_max",
    )
    parser.add_argument("--min-depth", type=float, default=0.1, help="最小深度")
    parser.add_argument("--max-depth", type=float, default=1.5, help="最大深度")

    args = parser.parse_args()

    example(
        serial=args.serial,
        depth_resolution=_parse_resolution(args.depth_res),
        color_resolution=_parse_resolution(args.color_res),
        fps=args.fps,
        npoints=args.npoints,
        bound=args.bound,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        device=args.device,
        depth_hole_filling=args.hole_filling,
    )