import cv2
import numpy as np
import torch


def _ransac_from_matches(kpts_a, kpts_b):
    src = np.ascontiguousarray(kpts_a, dtype=np.float32).reshape(-1, 1, 2)
    dst = np.ascontiguousarray(kpts_b, dtype=np.float32).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    inliers = int(mask.sum()) if mask is not None else 0
    return H, inliers


def find_homography_sift(img_a, img_b):
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.06, edgeThreshold=10)
    kp_a, des_a = sift.detectAndCompute(img_a, None)
    kp_b, des_b = sift.detectAndCompute(img_b, None)

    if des_a is None or des_b is None or len(kp_a) < 4 or len(kp_b) < 4:
        return None, 0

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    matcher = cv2.FlannBasedMatcher(index_params, search_params)

    matches = matcher.knnMatch(des_a, des_b, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good.append(m)

    if len(good) < 4:
        return None, len(good)

    src = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    return _ransac_from_matches(src, dst)


def find_homography_lightglue(img_a, img_b, max_keypoints=2048):
    from lightglue import LightGlue, SuperPoint
    from lightglue.utils import rbd

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(device)
        matcher = LightGlue(features="superpoint").eval().to(device)
    except Exception:
        return None, 0

    rgb_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)
    rgb_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)

    tensor_a = torch.from_numpy(rgb_a).permute(2, 0, 1).float()[None] / 255.0
    tensor_b = torch.from_numpy(rgb_b).permute(2, 0, 1).float()[None] / 255.0
    tensor_a, tensor_b = tensor_a.to(device), tensor_b.to(device)

    try:
        feats_a = extractor.extract(tensor_a)
        feats_b = extractor.extract(tensor_b)
        matches_dict = matcher({"image0": feats_a, "image1": feats_b})
    except Exception:
        return None, 0

    feats_a, feats_b, matches_dict = (rbd(x) for x in [feats_a, feats_b, matches_dict])
    matches = matches_dict["matches"].cpu().numpy()
    if len(matches) < 4:
        return None, len(matches)

    kpts_a = feats_a["keypoints"].cpu().numpy()
    kpts_b = feats_b["keypoints"].cpu().numpy()
    src = kpts_a[matches[:, 0]]
    dst = kpts_b[matches[:, 1]]

    return _ransac_from_matches(src, dst)


def find_homography(img_a, img_b, method="sift", max_keypoints=2048):
    if method == "lightglue":
        H, inliers = find_homography_lightglue(img_a, img_b, max_keypoints)
        if H is not None:
            return H, inliers
    return find_homography_sift(img_a, img_b)


def compute_overlap(h_a, w_a, h_b, w_b, H):
    corners_a = np.float32([[0, 0], [w_a, 0], [w_a, h_a], [0, h_a]]).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners_a, H).reshape(-1, 2)

    mask_b = np.zeros((h_b, w_b), dtype=np.uint8)
    pts = np.clip(warped, 0, [w_b, h_b]).astype(np.int32)
    cv2.fillPoly(mask_b, [pts.reshape(-1, 1, 2)], 1)

    H_inv = np.linalg.inv(H)
    corners_b = np.float32([[0, 0], [w_b, 0], [w_b, h_b], [0, h_b]]).reshape(-1, 1, 2)
    warped_b = cv2.perspectiveTransform(corners_b, H_inv).reshape(-1, 2)

    mask_a = np.zeros((h_a, w_a), dtype=np.uint8)
    pts_a = np.clip(warped_b, 0, [w_a, h_a]).astype(np.int32)
    cv2.fillPoly(mask_a, [pts_a.reshape(-1, 1, 2)], 1)

    return mask_a, mask_b, H_inv
