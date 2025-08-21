# final.py
import cv2
import numpy as np
import os

# ---------- 基础 I/O ----------
def read_image_any(basename):
    for ext in (".png", ".jpg", ".jpeg"):
        p = basename + ext
        if os.path.exists(p):
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is not None:
                return img, p
    raise FileNotFoundError(f"找不到 {basename}.png/.jpg")

def load_H(path="H.txt"):
    H = np.loadtxt(path)
    if H.shape != (3,3):
        raise ValueError("H.txt 必须是 3x3 矩阵")
    return H.astype(np.float64)

# ---------- 几何辅助 ----------
def to_h(pts):  # (N,2)->(N,3)
    return np.hstack([pts, np.ones((pts.shape[0],1), dtype=pts.dtype)])

def from_h(pts_h):  # (N,3)->(N,2)
    return pts_h[:, :2] / (pts_h[:, 2:3] + 1e-12)

def warp_corners(corners, H):
    pts_h = to_h(corners).astype(np.float64)
    w = (H @ pts_h.T).T
    return from_h(w)

def build_canvas_aligned(left, right, H_lr, target_size=None):
    """
    已知：x_right ≈ H_lr * x_left
    目标：把 right 拉回 left 坐标系（用 H_inv），与 left 共同放到同一画布。
    如果给了 target_size，则强制使用该尺寸（与 panorama_bbox_preview 保持一致）。
    """
    hL, wL = left.shape[:2]
    hR, wR = right.shape[:2]
    H_inv = np.linalg.inv(H_lr)

    left_c  = np.array([[0,0],[wL,0],[wL,hL],[0,hL]], np.float64)
    right_c = np.array([[0,0],[wR,0],[wR,hR],[0,hR]], np.float64)
    right_in_left = warp_corners(right_c, H_inv)

    all_pts = np.vstack([left_c, right_in_left])
    min_xy = np.floor(all_pts.min(axis=0)).astype(int)
    max_xy = np.ceil(all_pts.max(axis=0)).astype(int)

    tx, ty = -min(0, min_xy[0]), -min(0, min_xy[1])
    T = np.array([[1,0,tx],[0,1,ty],[0,0,1]], np.float64)

    pano_w = int(max(max_xy[0] + tx, wL + tx))
    pano_h = int(max(max_xy[1] + ty, hL + ty))

    if target_size is not None:
        pano_w, pano_h = target_size

    # warp right -> canvas
    M = T @ H_inv
    Rc = cv2.warpPerspective(right, M, (pano_w, pano_h))
    maskR = cv2.warpPerspective(np.ones((hR, wR), np.uint8)*255, M, (pano_w, pano_h)) > 0

    # paste left -> canvas
    Lc = np.zeros_like(Rc)
    Lc[ty:ty+hL, tx:tx+wL] = left
    maskL = np.zeros((pano_h, pano_w), bool)
    maskL[ty:ty+hL, tx:tx+wL] = True

    return Lc, Rc, maskL, maskR

# ---------- 亮度与融合 ----------
def exposure_compensate(Lc, Rc, maskL, maskR):
    """重叠区鲁棒中位数增益，让左图靠近右图"""
    overlap = maskL & maskR
    if overlap.sum() < 50:
        return Lc, Rc
    L = Lc[overlap].astype(np.float64)
    R = Rc[overlap].astype(np.float64)
    L_med = np.median(L, axis=0) + 1e-6
    R_med = np.median(R, axis=0)
    gain = np.clip(R_med / L_med, 0.6, 1.6)
    outL = Lc.astype(np.float64)
    outL[maskL] = np.clip(outL[maskL] * gain, 0, 255)
    return outL.astype(np.uint8), Rc

def alpha_feather(maskL, maskR):
    """距离变换羽化权重：靠左图内部权重大，靠右图内部权重小"""
    a = np.zeros(maskL.shape, np.float32)
    union = maskL | maskR
    if not union.any():
        return a
    dL = cv2.distanceTransform((maskL.astype(np.uint8))*255, cv2.DIST_L2, 3).astype(np.float32)
    dR = cv2.distanceTransform((maskR.astype(np.uint8))*255, cv2.DIST_L2, 3).astype(np.float32)
    a = dL / (dL + dR + 1e-6)
    a[maskL & (~maskR)] = 1.0
    a[(~maskL) & maskR] = 0.0
    a[~union] = 0.0
    return a

def build_pyr(img, L):
    pyr = [img.astype(np.float32)]
    for _ in range(1, L):
        img = cv2.pyrDown(img)
        pyr.append(img.astype(np.float32))
    return pyr

def lap_pyr(img, L):
    gp = build_pyr(img, L)
    lp = []
    for i in range(L-1):
        up = cv2.pyrUp(gp[i+1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        lp.append(gp[i] - up)
    lp.append(gp[-1])
    return lp

def lap_recon(lp):
    img = lp[-1]
    for i in range(len(lp)-2, -1, -1):
        img = cv2.pyrUp(img, dstsize=(lp[i].shape[1], lp[i].shape[0])) + lp[i]
    return np.clip(img, 0, 255).astype(np.uint8)

def multiband_blend(Lc, Rc, alpha, levels=5):
    H, W = alpha.shape
    levels = max(2, min(levels, int(np.floor(np.log2(min(H, W))) - 2)))
    a_gp = build_pyr(alpha.astype(np.float32), levels)
    out_channels = []
    for c in range(3):
        L_lp = lap_pyr(Lc[:,:,c], levels)
        R_lp = lap_pyr(Rc[:,:,c], levels)
        B_lp = []
        for l in range(levels):
            a = a_gp[l]
            B_lp.append(L_lp[l]*a + R_lp[l]*(1.0 - a))
        out_channels.append(lap_recon(B_lp))
    return cv2.merge(out_channels)

# ---------- 主流程 ----------
def main():
    # 读取预览图尺寸（作为“主要处理对象”的参考几何）
    pano_prev, prev_path = read_image_any("panorama_bbox_preview")
    target_size = (pano_prev.shape[1], pano_prev.shape[0])

    # 读取原图 & 单应矩阵
    left,  _ = read_image_any("left")
    right, _ = read_image_any("right")
    H = load_H("H.txt")

    # 重新按预览的尺寸对齐到同一画布（确保几何一致）
    Lc, Rc, maskL, maskR = build_canvas_aligned(left, right, H, target_size=target_size)

    # 曝光补偿（让左图向右图靠拢）
    L_adj, R_adj = exposure_compensate(Lc, Rc, maskL, maskR)

    # 距离羽化权重
    alpha = alpha_feather(maskL, maskR)
    cv2.imwrite('alpha_vis.png', (alpha * 255).astype(np.uint8))

    # 快速羽化版（做个对照）
    feather = (L_adj.astype(np.float32) * alpha[...,None] +
               R_adj.astype(np.float32) * (1.0 - alpha[...,None]))
    feather = np.clip(feather, 0, 255).astype(np.uint8)
    cv2.imwrite("pano_feather_from_preview_size.png", feather)

    # 多频段融合（推荐）
    seamless = multiband_blend(L_adj, R_adj, alpha, levels=5)
    cv2.imwrite("panorama_final.png", seamless)
    cv2.imwrite("pano_seamless.png", seamless)

    # 简单差异图（看和原预览的改进）
    diff = cv2.absdiff(pano_prev, seamless)
    diff_vis = np.minimum(diff*2, 255).astype(np.uint8)
    cv2.imwrite("preview_vs_final_diff.png", diff_vis)

    print("[INFO] 参考预览：", prev_path, " 尺寸=", target_size)
    print("[INFO] 输出：pano_seamless.png（多频融合）、pano_feather_from_preview_size.png（羽化对照）")
    print("[INFO] 附加：alpha_vis.png（权重可视）、preview_vs_final_diff.png（与预览差异可视）、panorama_final.png（同pano_seamless备份）")

if __name__ == "__main__":
    main()