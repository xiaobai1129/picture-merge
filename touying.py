import cv2
import numpy as np

def load_h(path="H.txt"):
    H = np.loadtxt(path)
    if H.shape != (3, 3):
        raise ValueError("H.txt must be a 3x3 matrix")
    return H

def to_homogeneous(pts):
    return np.hstack([pts, np.ones((pts.shape[0], 1), dtype=pts.dtype)])

def from_homogeneous(pts_h):
    pts = pts_h[:, :2] / (pts_h[:, 2:3] + 1e-12)
    return pts

def warp_corners(corners, H):
    # corners: (4,2), H: 3x3
    pts_h = to_homogeneous(corners).astype(np.float64)
    warped = (H @ pts_h.T).T
    return from_homogeneous(warped)

def main():
    # 读取图像（PNG）
    left = cv2.imread("left.jpg", cv2.IMREAD_COLOR)
    right = cv2.imread("right.jpg", cv2.IMREAD_COLOR)
    if left is None:
        raise FileNotFoundError("无法读取 left.jpg")
    if right is None:
        raise FileNotFoundError("无法读取 right.jpg")

    hL, wL = left.shape[:2]
    hR, wR = right.shape[:2]

    # 读取单应矩阵：我们之前定义的是 x_right ≈ H * x_left
    H = load_h("H.txt").astype(np.float64)

    # 需要将 right 映射到 left 的坐标系，因此用 H_inv
    H_inv = np.linalg.inv(H)

    # 四个角点
    left_corners = np.array([[0, 0], [wL, 0], [wL, hL], [0, hL]], dtype=np.float64)
    right_corners = np.array([[0, 0], [wR, 0], [wR, hR], [0, hR]], dtype=np.float64)

    # 将 right 的角点用 H_inv 变换到 left 坐标系
    right_in_left = warp_corners(right_corners, H_inv)

    # 合并 corner，估计全景范围
    all_pts = np.vstack([left_corners, right_in_left])

    min_xy = np.floor(all_pts.min(axis=0)).astype(np.int32)
    max_xy = np.ceil(all_pts.max(axis=0)).astype(np.int32)

    # 平移，保证坐标非负
    tx, ty = -min(0, min_xy[0]), -min(0, min_xy[1])
    T = np.array([[1, 0, tx],
                  [0, 1, ty],
                  [0, 0, 1]], dtype=np.float64)

    pano_w = int(max_xy[0] + tx)
    pano_h = int(max_xy[1] + ty)

    # 安全兜底，避免0或负
    pano_w = max(pano_w, wL + tx)
    pano_h = max(pano_h, hL + ty)

    # 透视映射 right -> 全景画布
    M = T @ H_inv
    warped_right = cv2.warpPerspective(right, M, (pano_w, pano_h))

    # 把 left 贴上去（直接覆盖版，后续可做融合）
    panorama = warped_right.copy()
    x0, y0 = int(tx), int(ty)
    # 放置区域确保画布够大
    panorama[y0:y0 + hL, x0:x0 + wL] = left

    # 保存中间和最终结果
    cv2.imwrite("warped_right.jpg", warped_right)
    cv2.imwrite("panorama_bbox_preview.jpg", panorama)  # 简单覆盖的拼接预览

    # 另外输出一下关键几何信息，便于你检查
    info = {
        "left_size": (wL, hL),
        "right_size": (wR, hR),
        "min_xy_before_shift": (int(min_xy[0]), int(min_xy[1])),
        "shift_tx_ty": (int(tx), int(ty)),
        "pano_size": (pano_w, pano_h)
    }
    print("[INFO]", info)
    print("[SAVE] warped_right.jpg, panorama_bbox_preview.jpg")

if __name__ == "__main__":
    main()