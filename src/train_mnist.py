import os
import numpy as np
from joblib import dump

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from torchvision import datasets
from torchvision.transforms import ToTensor

from features import hog_features
from preprocess import normalize_dataset_img28


MODEL_PATH = os.path.join("models", "svm_hog.joblib")


def load_mnist_numpy(limit_train=10000, limit_test=2000):
    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=ToTensor())
    test_ds = datasets.MNIST(root="./data", train=False, download=True, transform=ToTensor())

    n_train = min(limit_train, len(train_ds))
    n_test = min(limit_test, len(test_ds))
    # 存储图像和标签
    X_train = np.zeros((n_train, 28, 28), dtype=np.uint8)
    y_train = np.zeros((n_train,), dtype=np.int64)

    X_test = np.zeros((n_test, 28, 28), dtype=np.uint8)
    y_test = np.zeros((n_test,), dtype=np.int64)
    # 加载数据并预处理
    for i in range(n_train):
        img_t, label = train_ds[i]
        img28 = (img_t.squeeze(0).numpy() * 255).astype(np.uint8)
        X_train[i] = normalize_dataset_img28(img28, dataset="mnist")
        y_train[i] = int(label)

    for i in range(n_test):
        img_t, label = test_ds[i]
        img28 = (img_t.squeeze(0).numpy() * 255).astype(np.uint8)
        X_test[i] = normalize_dataset_img28(img28, dataset="mnist")
        y_test[i] = int(label)

    return X_train, y_train, X_test, y_test

# 从 28x28 图像矩阵提取 HOG 特征，返回特征矩阵
def extract_hog_matrix(X_imgs: np.ndarray) -> np.ndarray:
    feats = [hog_features(im) for im in X_imgs]
    return np.vstack(feats)


def main():
    os.makedirs("models", exist_ok=True)

    limit_train = 10000
    limit_test = 2000

    print(f"[MNIST] Loading (train={limit_train}, test={limit_test}) ...")
    X_train, y_train, X_test, y_test = load_mnist_numpy(limit_train, limit_test)

    print("[MNIST] Extracting HOG features ...")
    Xtr = extract_hog_matrix(X_train)
    Xte = extract_hog_matrix(X_test)
    print("[MNIST] Feature dim:", Xtr.shape[1])

    print("[MNIST] Training Linear SVM ...")
    clf = make_pipeline(
        StandardScaler(with_mean=False),
        LinearSVC(C=1.0, max_iter=5000),
    )
    clf.fit(Xtr, y_train)#在训练特征上训练 pipeline

    print("[MNIST] Evaluating ...")
    pred = clf.predict(Xte)
    acc = accuracy_score(y_test, pred)
    print("[MNIST] Accuracy:", acc)

    payload = {
        "model": clf,
        "classes": [str(i) for i in range(10)],  # 显示用
        "dataset": "mnist",
    }
    dump(payload, MODEL_PATH)
    print("[MNIST] Saved model to:", MODEL_PATH)


if __name__ == "__main__":
    main()