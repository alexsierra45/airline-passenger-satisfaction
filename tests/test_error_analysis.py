import numpy as np
import pandas as pd

from satisfaction.diagnostics import error_analysis, feature_profile


def test_error_analysis_counts():
    t = np.array([0, 0, 1, 1])
    proba = np.array([
        [0.95, 0.2, 0.8, 0.02],   # seed 0: wrong on ex.0 and ex.3
        [0.97, 0.7, 0.9, 0.05],   # seed 1: wrong on ex.0, ex.1, ex.3
    ])
    ea = error_analysis(proba, t)
    assert ea.errors_per_example.tolist() == [2, 1, 0, 2]
    assert ea.consistent.tolist() == [True, False, False, True]
    assert ea.confident_consistent.tolist() == [True, False, False, True]
    assert ea.summary()["consistentes: falsos positivos"] == 1
    assert ea.mean_seed_error == 5 / 8


def test_feature_profile_sign():
    frame = pd.DataFrame({"a": [1.0, 1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0, 1.0]})
    prof = feature_profile(frame, np.array([True, True, False, False]), top=2)
    assert prof.index[0] == "a" and prof.loc["a", "diferencia (σ)"] > 0
