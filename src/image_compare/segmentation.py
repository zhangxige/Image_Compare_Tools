import cv2
import numpy as np


def segment_image(image_bgr, model_name="sam_b.pt", max_regions=100, model=None):
    if model is None:
        from ultralytics import SAM
        model = SAM(model_name)

    results = model(image_bgr)
    h, w = image_bgr.shape[:2]

    all_masks = []
    for r in results:
        if r.masks is None:
            continue
        data = r.masks.data.cpu().numpy()
        for i in range(data.shape[0]):
            m = data[i]
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            binary = (m > 0.5).astype(np.uint8)
            if binary.sum() < h * w * 0.001:
                continue
            all_masks.append(binary)

    all_masks.sort(key=lambda x: x.sum(), reverse=True)
    return all_masks[:max_regions]
