# ===============================
# Standard & Numerical Libraries
# ===============================
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

# ===============================
# Scikit-Learn & FIGS Models
# ===============================
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.preprocessing import LabelBinarizer, StandardScaler
from imodels import FIGSClassifier, FIGSRegressor


class _DNNFeatureSelectionNet(nn.Module):
    """Deep neural bottleneck network for supervised latent feature extraction."""

    def __init__(self, in_dim, out_dim, hidden_dim=256, bottleneck_dim=32, dropout=0.35):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.BatchNorm1d(bottleneck_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(bottleneck_dim, out_dim)

    def forward(self, x):
        z = self.encoder(x)
        return self.head(z), z


class PyTorchDNNFeatureSelector:
    """Fits a supervised PyTorch DNN feature selector on training features only."""

    def __init__(
        self,
        task_type="classification",
        hidden_dim=256,
        bottleneck_dim=32,
        dropout=0.35,
        epochs=100,
        lr=1e-3,
        weight_decay=1e-2,
        preserve_tail_from=768,
        random_state=42,
    ):
        self.task_type = task_type
        self.hidden_dim = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.dropout = dropout
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.preserve_tail_from = preserve_tail_from
        self.random_state = random_state
        self.scaler_ = None
        self.net_ = None
        self.has_tail_ = False

    def fit_transform(self, X, y):
        X_arr = np.asarray(X, dtype=np.float32)
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_arr)
        self.has_tail_ = X_arr.shape[1] > self.preserve_tail_from

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        out_dim = 1 if self.task_type == "regression" else int(len(np.unique(y)))
        self.net_ = _DNNFeatureSelectionNet(
            in_dim=X_scaled.shape[1],
            out_dim=out_dim,
            hidden_dim=self.hidden_dim,
            bottleneck_dim=self.bottleneck_dim,
            dropout=self.dropout,
        )

        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        x_tensor = torch.tensor(X_scaled, dtype=torch.float32)

        if self.task_type == "regression":
            criterion = nn.MSELoss()
            y_tensor = torch.tensor(np.asarray(y, dtype=np.float32)[:, None], dtype=torch.float32)
        else:
            criterion = nn.CrossEntropyLoss()
            y_tensor = torch.tensor(np.asarray(y, dtype=np.int64), dtype=torch.long)

        self.net_.train()
        for _ in tqdm(range(self.epochs), desc="PyTorch DNN feature selection", leave=False):
            optimizer.zero_grad()
            preds, _ = self.net_(x_tensor)
            loss = criterion(preds, y_tensor)
            loss.backward()
            optimizer.step()

        return self.transform(X_arr)

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        X_scaled = self.scaler_.transform(X_arr)
        self.net_.eval()
        with torch.no_grad():
            _, z = self.net_(torch.tensor(X_scaled, dtype=torch.float32))
        z_np = z.cpu().numpy().astype(np.float32)
        if self.has_tail_:
            return np.hstack([z_np, X_arr[:, self.preserve_tail_from:]]).astype(np.float32)
        return z_np


class FastInterpretableGreedyTreeSumsClassifier(BaseEstimator, ClassifierMixin):
    """Proposed PyTorch DNN Feature Selection + Fast Interpretable Greedy-Tree Sums (FIGS) Classifier."""

    def __init__(
        self,
        max_rules=36,
        max_trees=8,
        min_impurity_decrease=0.0,
        use_dnn_selection=True,
        bottleneck_dim=32,
        dnn_epochs=120,
    ):
        self.max_rules = max_rules
        self.max_trees = max_trees
        self.min_impurity_decrease = min_impurity_decrease
        self.use_dnn_selection = use_dnn_selection
        self.bottleneck_dim = bottleneck_dim
        self.dnn_epochs = dnn_epochs
        self.classes_ = None
        self.estimators_ = []
        self.feature_selector_ = None
        self._is_binary = False
        self._binarizer = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        self.estimators_ = []

        if self.use_dnn_selection:
            self.feature_selector_ = PyTorchDNNFeatureSelector(
                task_type="classification",
                bottleneck_dim=self.bottleneck_dim,
                epochs=self.dnn_epochs,
            )
            X_fit = self.feature_selector_.fit_transform(X, y)
        else:
            self.feature_selector_ = None
            X_fit = X

        if n_classes <= 2:
            self._is_binary = True
            clf = FIGSClassifier(
                max_rules=self.max_rules,
                max_trees=self.max_trees,
                min_impurity_decrease=self.min_impurity_decrease,
            )
            for _ in tqdm(range(1), desc="Training Proposed FIGS Classifier", leave=False):
                clf.fit(X_fit, y)
            self.estimators_.append(clf)
        else:
            self._is_binary = False
            self._binarizer = LabelBinarizer()
            Y_bin = self._binarizer.fit_transform(y)
            for idx in tqdm(range(n_classes), desc="Training Proposed FIGS Classifier (Multi-Class)", leave=False):
                y_binary = Y_bin[:, idx]
                clf = FIGSClassifier(
                    max_rules=self.max_rules,
                    max_trees=self.max_trees,
                    min_impurity_decrease=self.min_impurity_decrease,
                )
                clf.fit(X_fit, y_binary)
                self.estimators_.append(clf)

        return self

    def _prepare_features(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.feature_selector_ is not None:
            return self.feature_selector_.transform(X)
        return X

    def predict_proba(self, X):
        X_eval = self._prepare_features(X)
        if self._is_binary:
            return self.estimators_[0].predict_proba(X_eval)

        prob_cols = []
        for clf in self.estimators_:
            p = clf.predict_proba(X_eval)
            if p.ndim == 2 and p.shape[1] >= 2:
                prob_cols.append(p[:, 1])
            else:
                prob_cols.append(p.ravel())

        probs = np.column_stack(prob_cols)
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return probs / row_sums

    def predict(self, X):
        probs = self.predict_proba(X)
        indices = np.argmax(probs, axis=1)
        return self.classes_[indices]

    def get_complexity(self):
        total_rules = 0
        total_trees = 0
        for est in self.estimators_:
            total_rules += int(getattr(est, "complexity_", 0) or 0)
            total_trees += len(getattr(est, "trees_", []) or [])
        return {"total_rules": total_rules, "total_trees": total_trees}


class FastInterpretableGreedyTreeSumsRegressor(BaseEstimator, RegressorMixin):
    """Proposed PyTorch DNN Feature Selection + Fast Interpretable Greedy-Tree Sums (FIGS) Regressor."""

    def __init__(
        self,
        max_rules=35,
        max_trees=8,
        min_impurity_decrease=0.0,
        use_dnn_selection=True,
        bottleneck_dim=24,
        dnn_epochs=160,
    ):
        self.max_rules = max_rules
        self.max_trees = max_trees
        self.min_impurity_decrease = min_impurity_decrease
        self.use_dnn_selection = use_dnn_selection
        self.bottleneck_dim = bottleneck_dim
        self.dnn_epochs = dnn_epochs
        self.regressor_ = None
        self.feature_selector_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        if self.use_dnn_selection:
            self.feature_selector_ = PyTorchDNNFeatureSelector(
                task_type="regression",
                bottleneck_dim=self.bottleneck_dim,
                epochs=self.dnn_epochs,
                weight_decay=0.05,
            )
            X_fit = self.feature_selector_.fit_transform(X, y)
        else:
            self.feature_selector_ = None
            X_fit = X

        self.regressor_ = FIGSRegressor(
            max_rules=self.max_rules,
            max_trees=self.max_trees,
            min_impurity_decrease=self.min_impurity_decrease,
        )
        for _ in tqdm(range(1), desc="Training Proposed FIGS Regressor", leave=False):
            self.regressor_.fit(X_fit, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        X_eval = self.feature_selector_.transform(X) if self.feature_selector_ is not None else X
        return self.regressor_.predict(X_eval)

    def get_complexity(self):
        return {
            "total_rules": int(getattr(self.regressor_, "complexity_", 0) or 0),
            "total_trees": len(getattr(self.regressor_, "trees_", []) or []),
        }


def build_figs_model(task_type="classification", max_rules=None, max_trees=None, min_impurity_decrease=0.0):
    """Factory entry point invoked by Main.py for the Proposed DNN-FIGS architecture."""
    if task_type == "regression":
        return FastInterpretableGreedyTreeSumsRegressor(
            max_rules=35 if max_rules is None else max_rules,
            max_trees=8 if max_trees is None else max_trees,
            min_impurity_decrease=min_impurity_decrease,
        )
    return FastInterpretableGreedyTreeSumsClassifier(
        max_rules=36 if max_rules is None else max_rules,
        max_trees=8 if max_trees is None else max_trees,
        min_impurity_decrease=min_impurity_decrease,
    )


def run_figs_operation(X_train, y_train, X_test, task_type="classification", max_rules=None):
    """Train Proposed DNN-FIGS model on training split and generate predictions on test split."""
    model = build_figs_model(task_type=task_type, max_rules=max_rules)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test) if task_type == "classification" else None
    return model, y_pred, y_score
