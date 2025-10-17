import cv2
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import imutils

# Path to dataset (folder structure: dataset/person1/, dataset/person2/, ...)
DATASET_PATH = 'dataset'

def get_images_and_labels(path):
    faces = []
    labels = []
    label_dict = {}
    label_id = 0

    for person_name in os.listdir(path):
        person_path = os.path.join(path, person_name)
        if not os.path.isdir(person_path):
            continue
        label_dict[label_id] = person_name
        for image_name in os.listdir(person_path):
            img_path = os.path.join(person_path, image_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (200, 200))
            faces.append(img.flatten())  # flatten image to 1D vector
            labels.append(label_id)
        label_id += 1
    return np.array(faces), np.array(labels), label_dict

print("Loading dataset...")
X, y, label_dict = get_images_and_labels(DATASET_PATH)
print(f"Dataset loaded: {len(X)} images")

# Split data for training/testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training SVM classifier...")
model = SVC(kernel='linear', probability=True)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred) * 100, "%")

# Iris Detection for New Image
def recognize_iris(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Error: Image not found.")
        return
    img = cv2.resize(img, (200, 200))
    flat = img.flatten().reshape(1, -1)
    pred = model.predict(flat)[0]
    name = label_dict[pred]
    print(f"Iris recognized as: {name}")

    cv2.imshow("Iris Image", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Test with a new image
test_image = 'test_images/iris1.jpg'  # path to test image
recognize_iris(test_image)
