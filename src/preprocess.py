import cv2
import numpy as np


def _center_to_28x28(binary_roi: np.ndarray) -> np.ndarray:
    """
    输入：二值图（前景白=255，背景黑=0），内容为裁剪后的数字区域
    输出：28x28 的二值图，内容居中
    """
    h, w = binary_roi.shape[:2]
    target = 20

    if h > w:
        new_h = target
        new_w = max(1, int(round(w * (target / h))))
    else:
        new_w = target
        new_h = max(1, int(round(h * (target / w))))

    resized = cv2.resize(binary_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    y0 = (28 - new_h) // 2
    x0 = (28 - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def preprocess_canvas_bgr_to_mnist28(img_bgr: np.ndarray) -> np.ndarray:
    """
    给 GUI 用：输入 BGR 图片，返回 28x28 uint8（0~255）：
    - 背景黑、笔迹白（MNIST/EMNIST 常用风格）
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 自适应确保“笔迹为白”
    white_ratio = (th > 0).mean()
    if white_ratio > 0.5:
        th = 255 - th

    ys, xs = np.where(th > 0)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((28, 28), dtype=np.uint8)

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    pad = 10
    x_min = max(0, x_min - pad)
    y_min = max(0, y_min - pad)
    x_max = min(th.shape[1] - 1, x_max + pad)
    y_max = min(th.shape[0] - 1, y_max + pad)

    roi = th[y_min:y_max + 1, x_min:x_max + 1]
    out28 = _center_to_28x28(roi)
    return out28

def normalize_dataset_img28(img28_uint8: np.ndarray, dataset: str, emnist_fix: str = "t_flipud") -> np.ndarray:
    """
    输入：来自 MNIST/EMNIST 的 28x28 uint8（0~255）
    输出：统一方向后的 28x28 uint8

    dataset:
      - "mnist"
      - "emnist"

    emnist_fix: 方向修正模式（只对 emnist 生效）
      - "none": 不修正
      - "transpose": 只转置
      - "t_flipud": 转置 + 上下翻转
      - "t_fliplr": 转置 + 左右翻转
      - "rot90cw": 顺时针旋转90度
      - "rot90ccw": 逆时针旋转90度
      - "rot180": 旋转180度
    """
    if img28_uint8.shape != (28, 28):
        raise ValueError(f"Expected (28,28), got {img28_uint8.shape}")

    out = img28_uint8.astype(np.uint8)

    if dataset.lower() == "emnist":
        if emnist_fix == "none":
            return out
        if emnist_fix == "transpose":
            return out.T
        if emnist_fix == "t_flipud":
            return np.flipud(out.T)
        if emnist_fix == "t_fliplr":
            return np.fliplr(out.T)
        if emnist_fix == "rot90cw":
            return np.rot90(out, k=3)
        if emnist_fix == "rot90ccw":
            return np.rot90(out, k=1)
        if emnist_fix == "rot180":
            return np.rot90(out, k=2)

        raise ValueError(f"Unknown emnist_fix: {emnist_fix}")

    return out