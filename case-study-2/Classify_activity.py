# -*- coding: utf-8 -*-
"""
Human activity recognition from smartphone IMU data.

Pipeline:
  1. Feature extraction: summary statistics of each 1-minute window, computed
     on the 6 sensor axes plus the magnitudes of acceleration and rotation
     (time-domain stats, frequency-domain stats, within-sensor correlations;
     214 features in total).
  2. Standardize features, then Linear Discriminant Analysis (default
     settings; no hyperparameters).
  3. Temporal smoothing: centered moving average of the predicted class
     probabilities over 5 consecutive windows, then take the most likely class.

Only uses the test *data* (for smoothing over time), never test labels.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

sensor_names = ['Acc_x', 'Acc_y', 'Acc_z', 'Gyr_x', 'Gyr_y', 'Gyr_z']
# Last row of training data for train/test split
train_end_index = 3511

# Smoothing window (number of consecutive 1-minute windows, odd)
smooth_window = 5


def _time_stats(C):
    """Time-domain statistics for each channel of C (n, 60, channels)."""
    mean = C.mean(axis=1)
    std = C.std(axis=1)
    q = np.percentile(C, [10, 25, 50, 75, 90], axis=1)
    centered = C - mean[:, None, :]
    m2 = (centered ** 2).mean(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        skewness = np.nan_to_num((centered ** 3).mean(axis=1) / m2 ** 1.5)
        kurt = np.nan_to_num((centered ** 4).mean(axis=1) / m2 ** 2 - 3)
    d = np.diff(C, axis=1)
    zero_cross = (np.diff(np.sign(centered), axis=1) != 0).mean(axis=1)
    autocorr1 = (centered[:, 1:] * centered[:, :-1]).mean(axis=1) / (
        centered.var(axis=1) + 1e-12)
    feats = [mean, std, C.min(axis=1), C.max(axis=1),
             C.max(axis=1) - C.min(axis=1), *q, q[3] - q[1], skewness, kurt,
             np.sqrt((C ** 2).mean(axis=1)), np.abs(d).mean(axis=1),
             d.std(axis=1), zero_cross, autocorr1]
    return np.concatenate(feats, axis=1)


def _freq_stats(C):
    """Frequency-domain statistics for each channel of C."""
    centered = C - C.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    power = power[:, 1:]  # drop the DC component
    total = power.sum(axis=1) + 1e-12
    bands = np.array_split(np.arange(power.shape[1]), 5)
    band_frac = [power[:, b].sum(axis=1) / total for b in bands]
    pn = power / total[:, None, :]
    entropy = -(pn * np.log(pn + 1e-12)).sum(axis=1)
    dominant = power.argmax(axis=1).astype(float)
    return np.concatenate([np.log(total), *band_frac, entropy, dominant],
                          axis=1)


def _correlations(X):
    """Correlation between axis pairs within each sensor."""
    out = []
    for a, b in [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]:
        xa = X[:, :, a] - X[:, :, a].mean(axis=1, keepdims=True)
        xb = X[:, :, b] - X[:, :, b].mean(axis=1, keepdims=True)
        out.append((xa * xb).mean(axis=1) /
                   (xa.std(axis=1) * xb.std(axis=1) + 1e-12))
    return np.stack(out, axis=1)


def extract_features(X):
    acc_mag = np.linalg.norm(X[:, :, 0:3], axis=2, keepdims=True)
    gyr_mag = np.linalg.norm(X[:, :, 3:6], axis=2, keepdims=True)
    C = np.concatenate([X, acc_mag, gyr_mag], axis=2)
    return np.hstack([_time_stats(C), _freq_stats(C), _correlations(X)])


def smooth_probabilities(P, w):
    """Centered moving average over w rows; edges repeat the end values."""
    if w <= 1:
        return P
    half = w // 2
    padded = np.concatenate([np.repeat(P[:1], half, axis=0), P,
                             np.repeat(P[-1:], half, axis=0)])
    csum = np.cumsum(np.vstack([np.zeros((1, P.shape[1])), padded]), axis=0)
    return (csum[w:] - csum[:-w]) / w


def predict_test(train_data, train_labels, test_data):
    train_features = extract_features(train_data)
    test_features = extract_features(test_data)

    scaler = StandardScaler()
    train_features_std = scaler.fit_transform(train_features)
    test_features_std = scaler.transform(test_features)

    lda = LinearDiscriminantAnalysis()
    lda.fit(train_features_std, train_labels)
    probs = lda.predict_proba(test_features_std)

    probs = smooth_probabilities(probs, smooth_window)
    test_outputs = lda.classes_[probs.argmax(axis=1)]

    return test_outputs


# Run this code only if being used as a script, not being imported
if __name__ == "__main__":
    # Load labels and training sensor data into 3-D array
    labels = np.loadtxt('labels_train_1.csv', dtype='int')
    data_slice_0 = np.loadtxt(sensor_names[0] + '_train_1.csv',
                              delimiter=',')
    data = np.empty((data_slice_0.shape[0], data_slice_0.shape[1],
                     len(sensor_names)))
    data[:, :, 0] = data_slice_0
    del data_slice_0
    for sensor_index in range(1, len(sensor_names)):
        data[:, :, sensor_index] = np.loadtxt(
            sensor_names[sensor_index] + '_train_1.csv', delimiter=',')

    # Split into training and test by row index. Do not use a random split as
    # rows are not independent!
    train_data = data[:train_end_index+1, :, :]
    train_labels = labels[:train_end_index+1]
    test_data = data[train_end_index+1:, :, :]
    test_labels = labels[train_end_index+1:]
    test_outputs = predict_test(train_data, train_labels, test_data)

    # Compute micro and macro-averaged F1 scores
    micro_f1 = f1_score(test_labels, test_outputs, average='micro')
    macro_f1 = f1_score(test_labels, test_outputs, average='macro')
    print(f'Micro-averaged F1 score: {micro_f1}')
    print(f'Macro-averaged F1 score: {macro_f1}')

    # Examine outputs compared to labels
    n_test = test_labels.size
    plt.subplot(2, 1, 1)
    plt.plot(np.arange(n_test), test_labels, 'b.')
    plt.xlabel('Time window')
    plt.ylabel('Target')
    plt.subplot(2, 1, 2)
    plt.plot(np.arange(n_test), test_outputs, 'r.')
    plt.xlabel('Time window')
    plt.ylabel('Output (predicted target)')
    plt.show()
