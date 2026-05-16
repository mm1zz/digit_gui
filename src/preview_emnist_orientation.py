import os
import numpy as np
import cv2

from torchvision.datasets import EMNIST
from torchvision.transforms import ToTensor

from preprocess import normalize_dataset_img28


OUT_DIR = "emnist_preview"


def save_grid(images, labels, title, path):
    # 拼成一张网格图方便看
    n = len(images)
    cols = 10
    rows = (n + cols - 1) // cols
    cell = 28
    grid = np.zeros((rows * cell, cols * cell), dtype=np.uint8)

    for i, img in enumerate(images):
        r = i // cols
        c = i % cols
        grid[r*cell:(r+1)*cell, c*cell:(c+1)*cell] = img

    # 放大显示更清楚
    grid_big = cv2.resize(grid, (grid.shape[1]*8, grid.shape[0]*8), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(path, grid_big)
    print(f"saved: {path}  title={title}  labels={labels}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    ds = EMNIST(root="./data", split="balanced", train=True, download=True, transform=ToTensor())

    # 取前20张作为示例（也可以改成随机）
    idxs = list(range(20))
    raw_imgs = []
    labels = []
    for i in idxs:
        img_t, y = ds[i]
        img28 = (img_t.squeeze(0).numpy() * 255).astype(np.uint8)
        raw_imgs.append(img28)
        labels.append(ds.classes[int(y)])

    fixes = ["none", "transpose", "t_flipud", "t_fliplr", "rot90cw", "rot90ccw", "rot180"]
    for fx in fixes:
        imgs_fx = [normalize_dataset_img28(im, dataset="emnist", emnist_fix=fx) for im in raw_imgs]
        out_path = os.path.join(OUT_DIR, f"preview_{fx}.png")
        save_grid(imgs_fx, "".join(labels), fx, out_path)

    print("Done. Open the images in emnist_preview/ and pick the fix that looks upright.")


if __name__ == "__main__":
    main()