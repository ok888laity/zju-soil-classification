"""附录的辅助分类器。fit 接收课程训练折及另行去重的辅助图像特征和标签。
复算分支融合可直接使用保存的逐图分数，无需准备完整的图像向量。
"""

from itertools import combinations
import numpy as np
from soil_io import normalize, centered

PAIRS = list(combinations(range(5), 2))
SIGNS = np.stack([np.eye(5)[a] - np.eye(5)[b] for a, b in PAIRS])


def kernel(x, s):
    return np.exp(2.2 * (x @ s.T - 1))


def fit(course_x, course_y, extra_x, extra_y):
    from sklearn.svm import SVC

    x = np.vstack([course_x, extra_x])
    y = np.r_[course_y, extra_y]
    center = x.mean(0)
    u = normalize(x - center)
    # Each course category has equal total training weight.
    # The auxiliary photographs have half the weight per category.
    sample = []
    for part, factor in [(course_y, 1.0), (extra_y, 0.5)]:
        counts = np.bincount(part, minlength=5)
        if min(counts) == 0:
            raise ValueError("每个训练来源均应包含五类")
        sample.extend((factor / counts[part]).tolist())
    sample = np.asarray(sample)
    k = kernel(u, u)
    svm = SVC(C=3.0, kernel="precomputed", decision_function_shape="ovo")
    svm.fit(k, y, sample_weight=sample / sample.mean())
    # Export only numerical arrays. No executable pickle is needed.
    limits = np.r_[0, svm.n_support_.cumsum()]
    weights = np.zeros((len(svm.support_), 10))
    for column, (a, b) in enumerate(PAIRS):
        i = slice(limits[a], limits[a + 1])
        j = slice(limits[b], limits[b + 1])
        weights[i, column] = svm.dual_coef_[b - 1, i]
        weights[j, column] = svm.dual_coef_[a, j]
    out = dict(
        centroid=center,
        support=u[svm.support_],
        beta=weights,
        bias=svm.intercept_.copy(),
    )
    np.testing.assert_allclose(
        k[:, svm.support_] @ weights + out["bias"], svm.decision_function(k), atol=1e-9
    )
    return out


def predict(x, params):
    a = kernel(normalize(x - params["centroid"]), params["support"])
    votes = np.tanh(2 * (a @ params["beta"] + params["bias"])) @ SIGNS
    return centered(votes)
