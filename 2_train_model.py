"""
تدريب موديل KNN لتصنيف مربع/دائرة من داتا جاهزة (train/test)
=============================================================
هيكل الفولدرات المتوقع:

dataset/
    train/
        circle/
        square/
    test/
        circle/
        square/

كل صورة (ملوّنة أصلاً) بتتحول لأبيض وأسود + استخراج حواف (Canny)،
وبعدين البكسلات نفسها بتتحول لمتجه (Vector) هو اللي بيدخل على KNN.
"""

import os
import cv2
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

IMG_SIZE = 32  # حجم موحد لكل الصور قبل ما تتحول لمتجه بكسلات
DATASET_DIR = "dataset"
MODEL_PATH = "knn_model.joblib"

CLASSES = {"square": 0, "circle": 1}


def preprocess(img_bgr):
    """صورة ملونة -> Grayscale -> Canny edges -> Resize -> Flatten"""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    resized = cv2.resize(edges, (IMG_SIZE, IMG_SIZE))
    return resized.flatten()


def load_split(split_name):
    """split_name = 'train' أو 'test'"""
    X, y = [], []
    split_dir = os.path.join(DATASET_DIR, split_name)

    for class_name, label in CLASSES.items():
        folder = os.path.join(split_dir, class_name)
        if not os.path.isdir(folder):
            print(f"⚠️ تحذير: المجلد غير موجود: {folder}")
            continue

        for filename in os.listdir(folder):
            img_path = os.path.join(folder, filename)
            img = cv2.imread(img_path)  # نقرأها ملوّنة زي ما هي أصلاً
            if img is None:
                continue
            feature = preprocess(img)
            X.append(feature)
            y.append(label)

    return np.array(X), np.array(y)


def main():
    print("📂 تحميل بيانات التدريب (train)...")
    X_train, y_train = load_split("train")
    print(f"   عدد صور التدريب: {len(X_train)} "
          f"(square: {np.sum(y_train == 0)}, circle: {np.sum(y_train == 1)})")

    print("📂 تحميل بيانات الاختبار (test)...")
    X_test, y_test = load_split("test")
    print(f"   عدد صور الاختبار: {len(X_test)} "
          f"(square: {np.sum(y_test == 0)}, circle: {np.sum(y_test == 1)})")

    if len(X_train) == 0:
        print("❌ ما في صور تدريب. تأكد من هيكل dataset/train/circle و dataset/train/square")
        return

    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train, y_train)

    if len(X_test) > 0:
        preds = knn.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"\n✅ دقة الموديل على بيانات test: {acc * 100:.2f}%\n")
        print(classification_report(y_test, preds, target_names=["square", "circle"]))
    else:
        print("⚠️ ما في بيانات test للتقييم، بس الموديل انحفظ.")

    joblib.dump(knn, MODEL_PATH)
    print(f"\n💾 تم حفظ الموديل في: {MODEL_PATH}")


if __name__ == "__main__":
    main()
