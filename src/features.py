import numpy as np
from skimage.feature import hog


def hog_features(img28: np.ndarray) -> np.ndarray:
    """
    输入：28x28 uint8（0~255），背景黑，笔迹白
    输出：HOG 特征向量（1D）
    """
    # HOG 通常用 0~1 float
    img = img28.astype(np.float32) / 255.0

    feat = hog(
        img,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return feat.astype(np.float32)