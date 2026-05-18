import numpy as np
from skimage.feature import hog


def hog_features(img28: np.ndarray) -> np.ndarray:
  
    
    # HOG 通常用 0~1 float
    img = img28.astype(np.float32) / 255.0

    feat = hog(
        img,
        orientations=9,
        pixels_per_cell=(4, 4),#pixels_per_cell=(4, 4) 表示每个 cell 是 4x4 像素
        cells_per_block=(2, 2),#cells_per_block=(2, 2) 表示每个 block 包含 2x2 个 cell
        block_norm="L2-Hys",#L2-Hys 是一种常用的 block normalization 方法，能提高对光照变化的鲁棒性
        feature_vector=True,#feature_vector=True 表示输出一个一维的特征向量，而不是一个多维的数组。这对于后续的分类器训练和预测更方便
    )
    return feat.astype(np.float32)