"""Three symmetric text features and a linear support-vector classifier."""

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from .base import jaccard


class SVM:
    def __init__(self, cfg, seed):
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 2),
            min_df=cfg["min_df"],
            sublinear_tf=True,
            norm="l2",
            lowercase=False,
        )
        self.clf = make_pipeline(
            StandardScaler(), LinearSVC(C=cfg["C"], dual=False, random_state=seed)
        )

    def features(self, texts):
        a, b = zip(*texts)
        x, z = (self.vectorizer.transform(t) for t in (a, b))
        # TF-IDF 行向量已经归一化。逐行内积即可，避免构造 n×n 矩阵。
        cosine = np.asarray(x.multiply(z).sum(axis=1)).ravel()
        return np.column_stack(
            (cosine, [jaccard(i, j) for i, j in texts], [abs(len(i) - len(j)) for i, j in texts])
        )

    def fit(self, texts, y):
        self.vectorizer.fit(s for pair in texts for s in pair)
        self.clf.fit(self.features(texts), y)

    def score(self, texts):
        return self.clf.decision_function(self.features(texts))

    def save(self, path):
        joblib.dump(self, path / "svm.joblib", compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path / "svm.joblib")
