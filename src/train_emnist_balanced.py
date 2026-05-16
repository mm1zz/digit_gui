import os
import numpy as np
from joblib import dump

from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from torchvision.datasets import EMNIST
from torchvision.transforms import ToTensor

from features import hog_features
from preprocess import normalize_dataset_img28


MODEL_PATH = os.path.join("models", "emnist_balanced_svm_hog.joblib")


def load_emnist_balanced_numpy(limit_train=20000, limit_test=5000):
    train_ds = EMNIST(root="./data", split="balanced", train=True, download=True, transform=ToTensor())
    test_ds = EMNIST(root="./data", split="balanced", train=False, download=True, transform=ToTensor())

    n_train = min(limit_train, len(train_ds))
    n_test = min(limit_test, len(test_ds))

    X_train = np.zeros((n_train, 28, 28), dtype=np.uint8)
    y_train = np.zeros((n_train,), dtype=np.int64)

    X_test = np.zeros((n_test, 28, 28), dtype=np.uint8)
    y_test = np.zeros((n_test,), dtype=np.int64)

    for i in range(n_train):
        img_t, label = train_ds[i]
        img28 = (img_t.squeeze(0).numpy() * 255).astype(np.uint8)
        X_train[i] = normalize_dataset_img28(img28, dataset="emnist", emnist_fix="transpose")
        y_train[i] = int(label)

    for i in range(n_test):
        img_t, label = test_ds[i]
        img28 = (img_t.squeeze(0).numpy() * 255).astype(np.uint8)
        X_test[i] = normalize_dataset_img28(img28, dataset="emnist", emnist_fix="transpose")
        y_test[i] = int(label)

    classes = list(train_ds.classes)  # 47个字符
    return X_train, y_train, X_test, y_test, classes


def extract_hog_matrix(X_imgs: np.ndarray) -> np.ndarray:
    feats = [hog_features(im) for im in X_imgs]
    return np.vstack(feats)


def main():
    os.makedirs("models", exist_ok=True)

    # EMNIST 类更多，建议默认比 MNIST 多用点数据
    limit_train = 20000
    limit_test = 5000

    print(f"[EMNIST Balanced] Loading (train={limit_train}, test={limit_test}) ...")
    X_train, y_train, X_test, y_test, classes = load_emnist_balanced_numpy(limit_train, limit_test)
    print("[EMNIST Balanced] Classes (47):", "".join(classes))

    print("[EMNIST Balanced] Extracting HOG features ...")
    Xtr = extract_hog_matrix(X_train)
    Xte = extract_hog_matrix(X_test)
    print("[EMNIST Balanced] Feature dim:", Xtr.shape[1])

    print("[EMNIST Balanced] Training Linear SVM ...")
    clf = make_pipeline(
        StandardScaler(with_mean=False),
        LinearSVC(C=1.0, max_iter=8000),
    )
    clf.fit(Xtr, y_train)

    print("[EMNIST Balanced] Evaluating ...")
    pred = clf.predict(Xte)
    acc = accuracy_score(y_test, pred)
    print("[EMNIST Balanced] Accuracy:", acc)

    payload = {
        "model": clf,
        "classes": classes,          # idx -> 字符
        "dataset": "emnist_balanced",
    }
    dump(payload, MODEL_PATH)
    print("[EMNIST Balanced] Saved model to:", MODEL_PATH)


if __name__ == "__main__":
    main()