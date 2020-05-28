import sys
from io import StringIO

import pandas as pd
from pathlib import Path
import cv2
import os
from skimage import feature
from sklearn.linear_model import SGDClassifier
import matplotlib.pyplot as plt
import numpy as np


def load_images(path):
    train = pd.read_csv("../train.csv", index_col=0)
    print(train.head())
    dir = Path(path)
    X_train = []
    X_test = []
    Y_train = []

    i = 0
    for elem in os.listdir(dir):
        origin_name = elem
        elem = elem.split(".")[0]
        if elem.split("_")[0] == "Train":
            img = cv2.imread("../images/" + origin_name)
            img = cv2.resize(img, (150,150))
            img = feature.hog(img) / 255.0
            X_train.append(img)
            if train["healthy"][str(elem)] == 1:
                Y_train.append(1)
            elif train["multiple_diseases"][str(elem)] == 1:
                Y_train.append(2)
            elif train["rust"][str(elem)] == 1:
                Y_train.append(3)
            elif train["scab"][str(elem)] == 1:
                Y_train.append(4)
        elif elem.split("_")[0] == "Test":
            img = cv2.imread("../images/" + origin_name)
            img = cv2.resize(img, (150, 150))
            img = feature.hog(img) / 255.0
            X_test.append(img)

            i += 1
            if i > 0 and i % 1000 == 0:
                print("[INFO] {}".format(i))

    old_stdout = sys.stdout
    sys.stdout = mystdout = StringIO()

    model = SGDClassifier(max_iter=10000)
    model.fit(X_train, Y_train)
    print(model.coef_)

    sys.stdout = old_stdout
    loss_history = mystdout.getvalue()
    loss_list = []
    for line in loss_history.split('\n'):
        if (len(line.split("loss: ")) == 1):
            continue
        loss_list.append(float(line.split("loss: ")[-1]))

    plt.figure()
    plt.plot(np.arange(len(loss_list)), loss_list)
    plt.xlabel("Time in epochs");
    plt.ylabel("Loss")
    plt.show()

    scene_predicted = model.predict(X_test)
    sample = pd.DataFrame(columns=['image_id', 'healthy', 'multiple_diseases', 'rust', 'scab'])
    print(scene_predicted)
    n = 0
    for result in scene_predicted:
        print(result)
        if result == 0:
            sample = sample.append({
                "image_id": "Test_"+str(n),
                "healthy": 1,
                "multiple_diseases": 0,
                "rust": 0,
                "scab": 0,
            }, ignore_index=True)
        elif result == 1:
            sample = sample.append({
                "image_id": "Test_" + str(n),
                "healthy": 0,
                "multiple_diseases": 1,
                "rust": 0,
                "scab": 0,
            }, ignore_index=True)
        elif result == 2:
            sample = sample.append({
                "image_id": "Test_" + str(n),
                "healthy": 0,
                "multiple_diseases": 0,
                "rust": 1,
                "scab": 0,
            }, ignore_index=True)
        elif result == 3:
            sample = sample.append({
                "image_id": "Test_" + str(n),
                "healthy": 0,
                "multiple_diseases": 0,
                "rust": 0,
                "scab": 1,
            }, ignore_index=True)
        n += 1
    sample.to_csv('sample.csv', index=False)

load_images("../images")




