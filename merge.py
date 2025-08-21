# merge.py
import cv2
import numpy as np
import os

INF = 1e15

def read_image_with_fallback(basename):
    # 优先读取 .png，读不到再尝试 .jpg
    for ext in [".png", ".jpg", ".jpeg"]:
        p = basename + ext
        if os.path.exists(p):
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is not None:
                return img, p
    raise FileNotFoundError(f"找不到 {basename}.png/.jpg")

def load_h(path="H.txt"):
    H = np.loadtxt(path)
    if H.shape != (3, 3):
        raise ValueError("H.txt 必须是 3x3 矩阵")
    return H.astype(np.float64)

def to_h(pts):
    return np.hstack([pts, np.ones((pts.shape[0], 1), dtype=pts.dtype)])

def from_h(pts_h):
    return pts_h[:, :2] / (pts_h[:, 2:3] + 1e-12)

def warp_corners(corners, H):
    pts_h = to_h(corners).astype(np.float64)
    warped = (H @ pts_h.T).T
    return from_h(warped)

def build_common_canvas(left, right, H_lr):
    """
    已知 x_right ≈ H_lr * x_left（single-matrix.py 的定义）
    为了把 right 映射到 left 的坐标系，用 H_inv。
    返回：
      Lc, Rc: 两张对齐到同一画布的图（同尺寸）
      maskL, maskR: 各自的有效像素掩码（bool）
      (tx, ty): 平移偏移
    """
    hL, wL = left.shape[:2]
    hR, wR = right.shape[:2]

    H_inv = np.linalg.inv(H_lr)

    left_corners  = np.array([[0,0],[wL,0],[wL,hL],[0,hL]], dtype=np.float64)
    right_corners = np.array([[0,0],[wR,0],[wR,hR],[0,hR]], dtype=np.float64)

    # 把 right 的角点映射到 left 坐标系
    right_in_left = warp_corners(right_corners, H_inv)

    all_pts = np.vstack([left_corners, right_in_left])
    min_xy = np.floor(all_pts.min(axis=0)).astype(np.int32)
    max_xy = np.ceil(all_pts.max(axis=0)).astype(np.int32)

    tx = -min(0, min_xy[0])
    ty = -min(0, min_xy[1])
    T = np.array([[1,0,tx],[0,1,ty],[0,0,1]], dtype=np.float64)

    pano_w = int(max_xy[0] + tx)
    pano_h = int(max_xy[1] + ty)
    pano_w = max(pano_w, wL + tx)
    pano_h = max(pano_h, hL + ty)

    # 映射 right 到画布
    M = T @ H_inv
    Rc = cv2.warpPerspective(right, M, (pano_w, pano_h))
    maskR = cv2.warpPerspective(np.ones((hR, wR), np.uint8)*255, M, (pano_w, pano_h)) > 0

    # 把 left 贴到画布
    Lc = np.zeros_like(Rc)
    Lc[ty:ty+hL, tx:tx+wL] = left
    maskL = np.zeros((pano_h, pano_w), dtype=bool)
    maskL[ty:ty+hL, tx:tx+wL] = True

    return Lc, Rc, maskL, maskR, (tx, ty)

def find_vertical_seam(cost, valid):
    """
    在矩形 ROI 内（cost 与 valid 同尺寸），找一条从 top 到 bottom 的最小代价路径。
    允许从上一行的 (x-1, x, x+1) 转移；无效像素(valid=False)视作不可走。
    返回 seam_x (长度=H)，每行一个列索引。
    """
    H, W = cost.shape
    dp = np.full((H, W), INF, dtype=np.float64)
    bp = np.full((H, W), -1, dtype=np.int32)

    # 第一行初始化
    row = 0
    for x in range(W):
        if valid[row, x]:
            dp[row, x] = cost[row, x]

    # 递推
    for y in range(1, H):
        for x in range(W):
            if not valid[y, x]:
                continue
            best_val = INF
            best_x = -1
            for dx in (-1, 0, 1):
                xp = x + dx
                if 0 <= xp < W and dp[y-1, xp] < best_val:
                    best_val = dp[y-1, xp]
                    best_x = xp
            if best_x >= 0:
                dp[y, x] = best_val + cost[y, x]
                bp[y, x] = best_x

    # 终止：最后一行中可行的最小值
    y = H - 1
    x_end = int(np.argmin(dp[y]))
    if not np.isfinite(dp[y, x_end]):
        raise RuntimeError("无法找到从顶到底的有效拼接线（重叠区域可能断裂）。")

    # 回溯
    seam = np.zeros(H, dtype=np.int32)
    seam[y] = x_end
    for y in range(H-1, 0, -1):
        seam[y-1] = bp[y, seam[y]]
        if seam[y-1] < 0:
            # 若中途断了，简单回填邻近列
            seam[y-1] = seam[y]

    return seam

def stitch_with_dp(Lc, Rc, maskL, maskR):
    """
    输入：对齐到同一画布的左右图及其掩码
    输出：最终全景 + seam 可视化
    规则：重叠区域内按“左侧用左图，右侧用右图”沿垂直 seam 切换。
    """
    H, W = maskL.shape
    overlap = maskL & maskR
    if not overlap.any():
        # 无重叠直接合并（取非空像素优先右图）
        pano = Lc.copy()
        pano[maskR] = Rc[maskR]
        return pano, None, overlap

    # 提取重叠区域的紧致矩形 ROI，且保证顶部和底部都存在有效像素
    rows = np.where(overlap.any(axis=1))[0]
    cols = np.where(overlap.any(axis=0))[0]
    y0, y1 = rows.min(), rows.max()
    x0, x1 = cols.min(), cols.max()

    L_roi = Lc[y0:y1+1, x0:x1+1].astype(np.int32)
    R_roi = Rc[y0:y1+1, x0:x1+1].astype(np.int32)
    V_roi = overlap[y0:y1+1, x0:x1+1]

    # 代价：像素差的通道平方和
    diff = L_roi - R_roi
    cost = (diff[...,0]**2 + diff[...,1]**2 + diff[...,2]**2).astype(np.float64)

    # 对无效处设为高代价但不可走：valid 掩码控制可达性
    seam_x_local = find_vertical_seam(cost, V_roi)

    # 构建结果图
    pano = np.zeros_like(Lc)
    # 先铺两边非重叠区域
    onlyL = maskL & (~maskR)
    onlyR = maskR & (~maskL)
    pano[onlyL] = Lc[onlyL]
    pano[onlyR] = Rc[onlyR]

    # 在重叠区域内，按 seam 左/右选择
    # 将局部 seam 映射回全图坐标
    for i, y in enumerate(range(y0, y1+1)):
        sx = x0 + int(seam_x_local[i])
        # 左侧（含 seam 位置）用左图，右侧用右图
        # 限制到当前行的重叠范围，避免覆盖到非重叠区
        # 找到当前行的有效列范围
        row_valid = np.where(overlap[y])[0]
        if row_valid.size == 0:
            continue
        x_min, x_max = row_valid[0], row_valid[-1]
        # 左半
        xl0 = x_min
        xl1 = min(sx, x_max)
        if xl1 >= xl0:
            pano[y, xl0:xl1+1] = Lc[y, xl0:xl1+1]
        # 右半
        xr0 = max(sx+1, x_min)
        xr1 = x_max
        if xr1 >= xr0:
            pano[y, xr0:xr1+1] = Rc[y, xr0:xr1+1]

    # 做个 seam 可视化（叠在平均图上便于查看）
    vis = ((Lc.astype(np.float32) + Rc.astype(np.float32))/2).astype(np.uint8)
    for i, y in enumerate(range(y0, y1+1)):
        x = x0 + int(seam_x_local[i])
        cv2.line(vis, (x, y), (x, y), (0,0,255), 1)  # 画细红线

    return pano, vis, overlap

def main():
    # 读图 & H
    left, left_path = read_image_with_fallback("left")
    right, right_path = read_image_with_fallback("right")
    H = load_h("H.txt")

    # 构建公共画布并对齐
    Lc, Rc, maskL, maskR, (tx, ty) = build_common_canvas(left, right, H)

    # 动态规划找 seam 并拼接
    pano, seam_vis, overlap = stitch_with_dp(Lc, Rc, maskL, maskR)

    # 保存结果
    cv2.imwrite("pano_dp.png", pano)
    if seam_vis is not None:
        # 叠加重叠区域边界可视化（可选）
        edge = (cv2.Canny((overlap.astype(np.uint8)*255), 0, 1) > 0)
        seam_vis[edge] = (0, 255, 255)  # 用黄线画重叠边界
        cv2.imwrite("seam_visual.png", seam_vis)

    hL, wL = left.shape[:2]
    hR, wR = right.shape[:2]
    print("[INFO] 输入：", left_path, (wL, hL), "|", right_path, (wR, hR))
    print("[INFO] 画布尺寸：", (Lc.shape[1], Lc.shape[0]), " 平移(tx,ty)=", (tx, ty))
    print("[SAVE] pano_dp.png", "以及", ("seam_visual.png" if seam_vis is not None else "(无 seam 可视)"))

if __name__ == "__main__":
    main()