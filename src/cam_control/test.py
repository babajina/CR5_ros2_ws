from FastSAM.segment_object import segment_object
from realsense import *
from pcd_utils import *
import cv2
import numpy as np
def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)
if __name__ == "__main__":
    cams = RealSense.list_cameras()
    if not cams:
        print("[ERROR] 未检测到 RealSense 相机")
        exit()

    print("检测到相机:")
    for c in cams:
        print(f"  {c['name']:30s} SN={c['serial']}  FW={c['firmware']}")

    serial = cams[0]["serial"]

    depth_resolution = (1280, 720)
    color_resolution = (1280, 720)
    fps = 30
    depth_hole_filling = False

    cam = RealSense(
        serial=serial,
        depth_resolution=depth_resolution,
        color_resolution=color_resolution,
        fps=fps,
        depth_hole_filling=depth_hole_filling,
    )

    cam.start()
    for _ in range(30):
        color_img, _ = cam.get_color_frame()
        color, depth, _ = cam.get_frame()
    # try:
    #     while True:
    #         cv2.imshow("color",color_img[..., ::-1])
    #         key = cv2.waitKey(1) & 0xFF
    # finally:
    #     cv2.destroyAllWindows()
    while True:
        color_img, _ = cam.get_color_frame()
        color, depth, _ = cam.get_frame()
        color_mask = segment_object(color_image = color_img, model_path = './FastSAM/weights/FastSAM_X.pt', save_mask=True)
        depth_mask = cam.color_mask2depth_mask(
            color_mask,
            depth,
            depth_scale=1.0,
            depth_trunc=np.inf
        )
        depth_mask = depth_mask > 0
        # =========================
        # mask向内腐蚀
        # =========================
        kernel = np.ones((3, 3), np.uint8)

        depth_mask = cv2.erode(
            depth_mask.astype(np.uint8),
            kernel,
            iterations=1
        ).astype(bool)

        # pcd = cam.frames_to_pointcloud(
        #                 color=color,
        #                 depth=depth,
        #                 mask = depth_mask,
        #                 bound=None,
        #                 npoints=16384,
        #                 min_depth=0.1,
        #                 max_depth=1.0,
        #             )
        # pcd_points = _to_numpy(pcd["pos"])
        # pcd_color = _to_numpy(pcd["color"])
        # obb = compute_obb(pcd_points)
        # vis_point_cloud_with_obb(pcd_points, pcd_color, obb)
        # vis_point_cloud(pcd_points, pcd_color, voxel_size=None)

        # 2. STL 与实测点云配准
        # T_cam_cup, reg = estimate_pose_by_icp(
        #     target_points=pcd_points,
        #     stl_path="./CAD_models/cup.STL",
        #     voxel_size=0.005,
        #     init_T=None,
        #     visualize=True
        # )