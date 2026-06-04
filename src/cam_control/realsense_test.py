from realsense import RealSense
import numpy as np
import cv2

print(cv2.__version__)
print(hasattr(cv2.aruco, "estimatePoseSingleMarkers"))
def get_aruco_detector():
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_7X7_50)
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
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    return detector


if __name__ == "__main__":
    cams = RealSense.list_cameras()
    if not cams:
        print("[ERROR] 未检测到 RealSense 相机")
        exit()

    print("检测到相机:")
    for c in cams:
        print(f"  {c['name']:30s} SN={c['serial']}  FW={c['firmware']}")

    serial = cams[0]["serial"]

    depth_resolution = (640, 480)
    color_resolution = (1280, 720)
    fps = 30
    depth_hole_filling = False

    # ArUco 实际边长，单位 m，按你的码真实尺寸修改
    marker_size = 0.065

    cam = RealSense(
        serial=serial,
        depth_resolution=depth_resolution,
        color_resolution=color_resolution,
        fps=fps,
        depth_hole_filling=depth_hole_filling,
    )

    cam.start()

    detector = get_aruco_detector()

    # 注意：这里使用 cam.get_intrinsics()
    # 如果你的 RealSense 类当前保存的是 depth intrinsics，
    # 且图像已经 align 到 depth，则可以这样用。
    camera_matrix = cam.get_color_intrinsics()
    
    dist_coeffs = cam.get_color_dist_coeffs()

    try:
        while True:
            color, ts = cam.get_rgb_frame()

            # color 是 RGB，OpenCV 显示和检测一般转 BGR/GRAY
            color_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)

            corners, ids, rejected = detector.detectMarkers(gray)

            if ids is not None and len(ids) > 0:
                cv2.aruco.drawDetectedMarkers(color_bgr, corners, ids)

                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                    corners,
                    marker_size,
                    camera_matrix,
                    dist_coeffs,
                )

                for i in range(len(ids)):
                    rvec = rvecs[i][0]
                    tvec = tvecs[i][0]

                    cv2.drawFrameAxes(
                        color_bgr,
                        camera_matrix,
                        dist_coeffs,
                        rvec,
                        tvec,
                        marker_size * 0.7,
                    )

                    R, _ = cv2.Rodrigues(rvec)

                    T_cam_aruco = np.eye(4)
                    T_cam_aruco[:3, :3] = R
                    T_cam_aruco[:3, 3] = tvec

                    marker_id = int(ids[i][0])
                    text = (
                        f"ID:{marker_id} "
                        f"x:{tvec[0]:.3f} y:{tvec[1]:.3f} z:{tvec[2]:.3f} m"
                    )

                    corner = corners[i][0][0].astype(int)
                    cv2.putText(
                        color_bgr,
                        text,
                        tuple(corner),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                    print(f"\nArUco ID {marker_id}")
                    print("T_camera_aruco =")
                    print(T_cam_aruco)

            cv2.imshow("RealSense RGB + ArUco Pose", color_bgr)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    finally:
        cam.stop()
        cv2.destroyAllWindows()