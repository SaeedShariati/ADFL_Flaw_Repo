#!/usr/bin/env python3
"""Shared dataset and model-training utilities."""
import os
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

N = 10
SEED = 12345
TFDS_DIR = os.environ.get('TFDS_DATA_DIR', os.path.expanduser('~/tensorflow_datasets'))


def load_digits_data():
    d = load_digits()
    return d.data.astype(np.float64) / 16.0, d.target.astype(int), (8, 8, 1)


def load_svhn_data():
    import tensorflow_datasets as tfds
    ds = tfds.load('svhn_cropped', split='train', data_dir=TFDS_DIR, as_supervised=True)
    X, y = [], []
    for img, label in tfds.as_numpy(ds):
        X.append(img)
        y.append(int(label))
    X = np.stack(X).astype(np.float64)
    y = np.asarray(y, dtype=int)
    X = X.mean(axis=3)
    X = X.reshape(len(X), 16, 2, 16, 2).mean(axis=(2, 4)) / 255.0
    return X.reshape(len(X), -1), y, (16, 16, 1)


def load_cifar_data():
    from tensorflow.keras.datasets import cifar10
    (X, y), _ = cifar10.load_data()
    X = X.astype(np.float64)
    y = y.ravel().astype(int)
    X = X.mean(axis=3)
    X = X.reshape(len(X), 16, 2, 16, 2).mean(axis=(2, 4)) / 255.0
    return X.reshape(len(X), -1), y, (16, 16, 1)


LOADERS = {'digits': load_digits_data, 'svhn': load_svhn_data, 'cifar': load_cifar_data}
PER_CLASS = {'digits': 15, 'svhn': 30, 'cifar': 30}
DTYPES = {'float32': np.float32, 'float64': np.float64}


def split_clients(y, rng, per_class):
    parts = [[] for _ in range(N)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])[:N * per_class]
        for k in range(N):
            parts[k].extend(idx[k * per_class:(k + 1) * per_class].tolist())
    return parts


def train_logreg(X, y, parts):
    models, accs = [], []
    for k in range(N):
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(X[parts[k]], y[parts[k]])
        models.append(np.concatenate([clf.coef_.ravel(), clf.intercept_]))
        accs.append(float(clf.score(X[parts[k]], y[parts[k]])))
    return np.stack(models), float(np.mean(accs))


def build_cnn(shape):
    import tensorflow as tf
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=shape),
        tf.keras.layers.Conv2D(8, 3, activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same'),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(10, activation='softmax'),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(0.01),
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return m


def train_cnn(X, y, parts, shape):
    import tensorflow as tf
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    models, accs = [], []
    for k in range(N):
        tf.keras.utils.set_random_seed(SEED + k)
        m = build_cnn(shape)
        Xk = X[parts[k]].reshape(-1, *shape)
        yk = y[parts[k]]
        m.fit(Xk, yk, epochs=40, batch_size=32, verbose=0)
        accs.append(float(m.evaluate(Xk, yk, verbose=0)[1]))
        models.append(np.concatenate([w.ravel() for w in m.get_weights()]))
    return np.stack(models), float(np.mean(accs))
