import os
import cv2
import numpy as np


def inv_T(T):
    R = T[:3, :3]
    t = T[:3, 3]

    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).reshape(3)
    return T


def rotation_error_deg(R1, R2):
    R_err = R1.T @ R2
    cos_theta = (np.trace(R_err) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def handeye_calibration(data_path, result_dir):
    data = np.load(data_path, allow_pickle=True)

    T_camera_aruco_list = data["T_camera_aruco"]

    T_world_eef_list = data["T_world_eef"]

    R_gripper2world = []
    t_gripper2world = []
    R_target2cam = []
    t_target2cam = []

    for i, (T_camera_aruco, T_world_eef) in enumerate(
        zip(T_camera_aruco_list, T_world_eef_list)
    ):
        T_camera_aruco = np.asarray(T_camera_aruco, dtype=np.float64)
        T_world_eef = np.asarray(T_world_eef, dtype=np.float64)

        # eef <- world
        T_eef_world = inv_T(T_world_eef)

        R_gripper2world.append(T_eef_world[:3, :3])
        t_gripper2world.append(T_eef_world[:3, 3].reshape(3, 1))

        # camera <- aruco
        R_target2cam.append(T_camera_aruco[:3, :3])
        t_target2cam.append(T_camera_aruco[:3, 3].reshape(3, 1))

    print("有效数据数量:", len(R_gripper2world))

    # 眼在手外：
    # 输入 eef <- world 和 camera <- aruco
    # 输出 world <- camera
    R_world_camera, t_world_camera = cv2.calibrateHandEye(
        R_gripper2base=R_gripper2world,
        t_gripper2base=t_gripper2world,
        R_target2cam=R_target2cam,
        t_target2cam=t_target2cam,
        method=cv2.CALIB_HAND_EYE_TSAI,
    )

    T_world_camera = make_T(R_world_camera, t_world_camera)

    print("\nT_world_camera = world <- camera")
    print(T_world_camera)

    os.makedirs(result_dir, exist_ok=True)
    np.save(
        os.path.join(result_dir, "T_world_camera.npy"),
        T_world_camera,
    )
    np.savetxt(
        os.path.join(result_dir, "T_world_camera.txt"),
        T_world_camera,
        fmt="%.8f",
    )

    # =========================
    # 验证 hand-eye 标定结果
    # =========================
    T_eef_aruco_list = []

    for T_camera_aruco, T_world_eef in zip(
        T_camera_aruco_list,
        T_world_eef_list,
    ):
        T_camera_aruco = np.asarray(T_camera_aruco, dtype=np.float64)
        T_world_eef = np.asarray(T_world_eef, dtype=np.float64)

        # eef <- world
        T_eef_world = inv_T(T_world_eef)

        # eef <- aruco
        T_eef_aruco = (
            T_eef_world
            @ T_world_camera
            @ T_camera_aruco
        )

        T_eef_aruco_list.append(T_eef_aruco)
        print(T_eef_aruco)

    T_eef_aruco_list = np.asarray(T_eef_aruco_list)

    translations = T_eef_aruco_list[:, :3, 3]
    rotations = T_eef_aruco_list[:, :3, :3]

    t_mean = np.mean(translations, axis=0)
    t_std = np.std(translations, axis=0)
    t_error = np.linalg.norm(translations - t_mean, axis=1)

    R_ref = rotations[0]
    r_errors = np.array([
        rotation_error_deg(R_ref, R)
        for R in rotations
    ])

    print("\n========== Hand-Eye Verification ==========")


    print("\n平移误差统计 [mm]:")
    print(f"mean: {np.mean(t_error) * 1000.0:.3f}")
    print(f"max : {np.max(t_error) * 1000.0:.3f}")

    print("\n旋转误差统计 [deg]:")
    print(f"mean: {np.mean(r_errors):.4f}")
    print(f"max : {np.max(r_errors):.4f}")

    T_eef_aruco_mean = np.eye(4)
    T_eef_aruco_mean[:3, :3] = R_ref
    T_eef_aruco_mean[:3, 3] = t_mean

    print("\n近似平均 T_eef_aruco:")
    print(T_eef_aruco_mean)


if __name__ == "__main__":
    data_path = "./handeye_data/data_quick.npz"
    result_dir = "./handeye_result"
    handeye_calibration(data_path, result_dir)