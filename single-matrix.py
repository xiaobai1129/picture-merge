# single-matrix.py
import numpy as np
import cv2
import argparse
from math import log

def _normalize_points(pts):
    """
    Hartley normalization: shift to centroid and scale so that mean distance == sqrt(2).
    pts: (N,2)
    return: pts_norm (N,2), T (3,3)
    """
    pts = np.asarray(pts, dtype=np.float64)
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = np.mean(np.sqrt(np.sum(shifted**2, axis=1))) + 1e-12
    scale = np.sqrt(2.0) / mean_dist
    T = np.array([
        [scale,    0.0,   -scale*centroid[0]],
        [0.0,      scale, -scale*centroid[1]],
        [0.0,      0.0,    1.0]
    ], dtype=np.float64)
    pts_h = np.c_[pts, np.ones(len(pts))]
    pts_n_h = (T @ pts_h.T).T
    return pts_n_h[:, :2], T

def _dlt_homography(pts1, pts2):
    """
    DLT (with normalization) to estimate H such that x2 ~ H * x1
    pts1, pts2: (N,2), N>=4
    """
    assert pts1.shape[0] >= 4 and pts2.shape[0] >= 4
    p1n, T1 = _normalize_points(pts1)
    p2n, T2 = _normalize_points(pts2)

    N = pts1.shape[0]
    A = []
    for i in range(N):
        x, y = p1n[i]
        xp, yp = p2n[i]
        A.append([-x, -y, -1,  0,  0,  0, x*xp, y*xp, xp])
        A.append([ 0,  0,  0, -x, -y, -1, x*yp, y*yp, yp])
    A = np.asarray(A, dtype=np.float64)

    # Solve Ah=0 via SVD
    try:
        _, _, Vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        return None
    h = Vt[-1, :]
    Hn = h.reshape(3, 3)

    # Denormalize: H = inv(T2) * Hn * T1
    H = np.linalg.inv(T2) @ Hn @ T1
    if abs(H[2,2]) < 1e-12:
        return None
    H /= H[2, 2]
    # Numerical sanity
    if not np.all(np.isfinite(H)):
        return None
    return H

def _reprojection_errors(H, pts1, pts2):
    """
    Forward reprojection error || (H*pt1)_xy - pt2 ||_2 per point.
    """
    N = pts1.shape[0]
    pts1_h = np.c_[pts1, np.ones(N)]
    proj = (H @ pts1_h.T).T
    proj_xy = proj[:, :2] / (proj[:, 2:3] + 1e-12)
    err = np.linalg.norm(proj_xy - pts2, axis=1)
    return err

def findHomographyMat(pts1, pts2, max_iters=4000, ransac_thresh=3.0, confidence=0.995, random_state=None):
    """
    Estimate homography with RANSAC + DLT(SVD).
    Args:
        pts1, pts2: Nx2 float arrays of matched points (x,y). N>=4.
        max_iters: max RANSAC iterations (upper bound).
        ransac_thresh: inlier threshold in pixels (forward projection error).
        confidence: desired success probability for adaptive RANSAC.
        random_state: int or None
    Returns:
        H_best: (3,3) homography
        inlier_mask: (N,) uint8 mask {0,1}
        stats: dict with details
    """
    rng = np.random.default_rng(random_state)
    pts1 = np.asarray(pts1, dtype=np.float64)
    pts2 = np.asarray(pts2, dtype=np.float64)
    N = pts1.shape[0]
    if N < 4:
        raise ValueError("Need at least 4 point correspondences.")

    best_inliers = None
    best_H = None
    best_count = 0

    s = 4  # minimal sample size
    it = 0
    # Adaptive stopping
    max_plan = max_iters

    while it < max_plan:
        # sample minimal subset
        idx = rng.choice(N, size=s, replace=False)
        H = _dlt_homography(pts1[idx], pts2[idx])
        if H is None:
            it += 1
            continue

        err = _reprojection_errors(H, pts1, pts2)
        inliers = (err <= ransac_thresh)
        count = int(inliers.sum())

        if count > best_count:
            best_count = count
            best_inliers = inliers.copy()
            best_H = H

            # update adaptive iteration cap
            w = best_count / float(N)
            w = min(max(w, 1e-6), 1.0 - 1e-6)
            denom = 1.0 - (w ** s)
            denom = max(denom, 1e-12)
            new_max = log(1.0 - confidence) / log(denom)
            max_plan = int(min(max_iters, max(new_max, it + 1)))
        it += 1

    if best_H is None or best_inliers is None or best_count < 4:
        raise RuntimeError("RANSAC failed to find a valid homography.")

    # Re-estimate H using all inliers
    in_idx = np.where(best_inliers)[0]
    H_refined = _dlt_homography(pts1[in_idx], pts2[in_idx])
    if H_refined is None:
        H_refined = best_H

    mask = np.zeros(N, dtype=np.uint8)
    mask[in_idx] = 1

    return H_refined, mask, {
        "iterations": it,
        "estimated_plan": max_plan,
        "inliers": int(mask.sum()),
        "total": int(N)
    }

def _extract_matches_sift(left_path="left.jpg", right_path="right.jpg", ratio=0.75, max_pairs=None):
    """
    Use SIFT + BF(KNN) + Lowe's ratio to produce matched point pairs.
    Returns pts1, pts2 (Nx2).
    """
    img1 = cv2.imread(left_path, cv2.IMREAD_COLOR)
    img2 = cv2.imread(right_path, cv2.IMREAD_COLOR)
    if img1 is None or img2 is None:
        raise FileNotFoundError("left.jpg/right.jpg not found or unreadable.")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)
    if des1 is None or des2 is None:
        raise RuntimeError("SIFT failed to detect features.")

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn = bf.knnMatch(des1, des2, k=2)

    good = []
    for m, n in knn:
        if m.distance < ratio * n.distance:
            good.append(m)
    if not good:
        raise RuntimeError("No good matches after ratio test.")

    # sort by distance, optional cap
    good.sort(key=lambda x: x.distance)
    if max_pairs is not None:
        good = good[:max_pairs]

    pts1 = np.float64([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float64([kp2[m.trainIdx].pt for m in good])
    return pts1, pts2

def main():
    parser = argparse.ArgumentParser(description="Estimate homography with custom RANSAC+SVD.")
    parser.add_argument("--left", default="left.jpg")
    parser.add_argument("--right", default="right.jpg")
    parser.add_argument("--iters", type=int, default=4000)
    parser.add_argument("--thresh", type=float, default=3.0, help="RANSAC inlier threshold (pixels)")
    parser.add_argument("--conf", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_pairs", type=int, default=None, help="Optional cap on matched pairs for speed")
    args = parser.parse_args()

    pts1, pts2 = _extract_matches_sift(args.left, args.right, ratio=0.75, max_pairs=args.max_pairs)
    print(f"[INFO] matched pairs after ratio test: {len(pts1)}")

    H, mask, stats = findHomographyMat(pts1, pts2,
                                       max_iters=args.iters,
                                       ransac_thresh=args.thresh,
                                       confidence=args.conf,
                                       random_state=args.seed)
    np.set_printoptions(precision=6, suppress=True)
    print("[RESULT] Homography H (x2 ~ H*x1):\n", H)
    print(f"[RESULT] Inliers: {stats['inliers']}/{stats['total']} | Iterations: {stats['iterations']} (cap {stats['estimated_plan']})")

    # 保存矩阵与内点掩码
    np.savetxt("H.txt", H)
    np.save("inlier_mask.npy", mask)
    print("[SAVE] H.txt, inlier_mask.npy")

if __name__ == "__main__":
    main()