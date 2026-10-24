"""
Fuzzy classifier (Task 4) support for scripts such as demo.py.

`FuzzyOvR` and `geometric_features` are copied unchanged from
fuzzy_classifier_kdef.ipynb. The notebook pickled the model while FuzzyOvR was
defined inside the notebook, so the pickle refers to `__main__.FuzzyOvR`;
`load_fuzzy_model` maps that name to the class below, so the saved model loads
without retraining. Requires pyFUME (numpy 1.24.4 environment).
"""
import contextlib
import io
import pickle

import numpy as np
import pandas as pd

FEATURES = ["mouth_open", "mouth_width", "eye_open", "brow_height", "brow_gap", "smile_ratio"]


def geometric_features(p):
    # p: (68, 2) array of landmark coordinates in pixels
    d = lambda a, b: np.linalg.norm(p[a] - p[b])
    eye_r, eye_l = p[36:42].mean(axis=0), p[42:48].mean(axis=0)
    iod = np.linalg.norm(eye_l - eye_r)

    def ear(s):  # eye aspect ratio, s = first index of the eye
        return (d(s + 1, s + 5) + d(s + 2, s + 4)) / (2.0 * d(s, s + 3))

    lip_centre_y = (p[51, 1] + p[57, 1]) / 2.0
    corners_y = (p[48, 1] + p[54, 1]) / 2.0
    return {
        "mouth_open":  d(62, 66) / iod,
        "mouth_width": d(48, 54) / iod,
        "eye_open":    (ear(36) + ear(42)) / 2.0,
        "brow_height": ((eye_r[1] - p[19, 1]) + (eye_l[1] - p[24, 1])) / (2.0 * iod),
        "brow_gap":    d(21, 22) / iod,
        "smile_ratio": (lip_centre_y - corners_y) / iod,
    }


class FuzzyOvR:
    # One-vs-rest wrapper around pyFUME Takagi-Sugeno models

    def __init__(self, nr_clus=3, model_order="zero", **kwargs):
        self.nr_clus, self.model_order, self.kwargs = nr_clus, model_order, kwargs

    def fit(self, X, y, feature_names):
        from pyfume import pyFUME
        self.classes_ = np.array(sorted(np.unique(y)))
        self.feature_names = list(feature_names)
        self.models_ = {}
        for c in self.classes_:
            frame = pd.DataFrame(X, columns=self.feature_names)
            frame["target"] = (y == c).astype(float)
            with contextlib.redirect_stdout(io.StringIO()):   # pyFUME is very chatty
                self.models_[c] = pyFUME(dataframe=frame, nr_clus=self.nr_clus,
                                         model_order=self.model_order, normalize="minmax",
                                         data_split_method="hold-out", percentage_training=1.0,
                                         save_simpful_code=False, verbose=False, **self.kwargs)
        return self

    def decision_function(self, X):
        return np.column_stack([self.models_[c].predict_label(X) for c in self.classes_])

    def predict(self, X):
        return self.classes_[self.decision_function(X).argmax(axis=1)]


class _NotebookUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name == "FuzzyOvR":
            return FuzzyOvR
        return super().find_class(module, name)


def load_fuzzy_model(path):
    """Return the dict saved by the notebook: {"model", "features", "neutral_delta"}."""
    with open(path, "rb") as f:
        bundle = _NotebookUnpickler(f).load()
    if bundle.get("neutral_delta"):
        raise ValueError("This fuzzy model uses neutral-relative features, which need a neutral "
                         "image of the same person; it cannot run on a live webcam.")
    return bundle


def landmarks_to_features(points, feature_names=FEATURES):
    """(68, 2) landmark array in pixels -> 1 x n feature row in the model's column order."""
    f = geometric_features(points)
    return np.array([[f[name] for name in feature_names]])
