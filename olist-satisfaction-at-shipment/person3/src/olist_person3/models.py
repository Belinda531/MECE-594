"""CPU, train-only wrappers. Model inputs retain one column per business feature."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import CLASSES, Partition, check_development_splits
from .evaluation import aligned_probabilities

# Only modelling knobs can be overridden. The objective, class order, categorical
# policy, CPU mode, seeds and training inputs are controlled by the wrapper.
PARAMETERS = {
    "catboost": {"iterations", "learning_rate", "depth", "l2_leaf_reg", "subsample"},
    "lightgbm": {"n_estimators", "learning_rate", "num_leaves", "reg_lambda", "subsample",
                 "min_child_samples", "max_depth", "colsample_bytree"},
    "xgboost": {"n_estimators", "learning_rate", "max_depth", "reg_lambda", "subsample",
                "min_child_weight", "colsample_bytree"},
}


def sample_weights(y, weighting):
    if set(y) != set(CLASSES):
        raise ValueError("Training requires all three classes")
    if weighting == "unweighted":
        return None
    if weighting != "balanced":
        raise ValueError("weighting must be unweighted or balanced")
    return y.map(len(y) / (3 * y.value_counts())).to_numpy(dtype=float)


@dataclass
class Inputs:
    names: tuple
    levels: dict

    @classmethod
    def fit(cls, X, features):
        levels = {name: sorted(X[name].dropna().astype(str).unique())
                  for name in X if features[name]["type"] == "categorical"}
        return cls(tuple(X), levels)

    def transform(self, X, backend):
        if tuple(X) != self.names:
            raise ValueError("Predictor names/order differ from training")
        result = pd.DataFrame(index=X.index)
        for i, name in enumerate(self.names):
            column = X[name]
            if name in self.levels:
                levels = self.levels[name]
                known = column.where(column.isin(levels))
                # XGBoost requires a nonempty category domain. When training has no
                # observed values every row stays missing, including at prediction time.
                cat = pd.Categorical(known, categories=levels or ["__empty_domain__"])
                if backend == "catboost":
                    # All observed values are encoded by nonnegative train-vocabulary IDs.
                    # -1 is reserved for missing and previously unseen categories.
                    result[f"f{i}"] = cat.codes.astype(str).astype(object)
                else:
                    result[f"f{i}"] = cat
            else:
                result[f"f{i}"] = column.astype(float)
        return result


@dataclass
class Model:
    backend: str
    estimator: object
    inputs: Inputs
    threads: int = 1

    def predict_proba(self, X):
        options = {"thread_count": self.threads} if self.backend == "catboost" else {}
        values = self.estimator.predict_proba(self.inputs.transform(X, self.backend), **options)
        p = aligned_probabilities(values, self.estimator.classes_, len(X))
        return pd.DataFrame(p, index=X.index, columns=CLASSES)


def train(part: Partition, features, backend, weighting, params, seed, threads=1, *,
          validation=None, patience=None) -> Model:
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    if part.name != "train" or not part.X.index.equals(part.y.index):
        raise ValueError("Training requires aligned training observations")
    if backend not in PARAMETERS or set(params) - PARAMETERS[backend]:
        raise ValueError(f"Unsupported model or hyperparameters: {backend} {params}")
    weights = sample_weights(part.y, weighting)
    inputs = Inputs.fit(part.X, features)
    X = inputs.transform(part.X, backend)
    if backend == "catboost":
        from catboost import CatBoostClassifier

        # Native one-hot splits only. Prevent target-based CTRs, including for tied handoffs.
        limit = max((len(values) + 1 for values in inputs.levels.values()), default=2)
        if limit > 65535:
            raise ValueError("CatBoost one-hot limit exceeded; agree on a train-only feature mapping")
        estimator = CatBoostClassifier(
            loss_function="MultiClass", classes_count=3, random_seed=seed, thread_count=threads,
            one_hot_max_size=max(2, limit), bootstrap_type="Bernoulli", allow_writing_files=False,
            cat_features=[i for i, name in enumerate(inputs.names) if name in inputs.levels],
            verbose=False, **params,
        )
    elif backend == "lightgbm":
        from lightgbm import LGBMClassifier

        estimator = LGBMClassifier(objective="multiclass", num_class=3, deterministic=True,
                                   force_col_wise=True, subsample_freq=1, n_jobs=threads,
                                   random_state=seed, verbosity=-1, **params)
    else:
        from xgboost import XGBClassifier

        estimator = XGBClassifier(objective="multi:softprob", num_class=3, enable_categorical=True,
                                  tree_method="hist", n_jobs=threads, random_state=seed, **params)
    fit_options = {}
    if validation is not None or patience is not None:
        if validation is None or type(patience) is not int or patience < 1:
            raise ValueError("Early stopping requires a validation partition and positive patience")
        check_development_splits(part, validation)
        if not validation.X.index.equals(validation.y.index):
            raise ValueError("Validation targets must align")
        evaluated = (inputs.transform(validation.X, backend), validation.y)
        if backend == "catboost":
            fit_options.update(eval_set=evaluated, early_stopping_rounds=patience, use_best_model=True)
        elif backend == "lightgbm":
            from lightgbm import early_stopping
            fit_options.update(eval_set=[evaluated], eval_metric="multi_logloss",
                               callbacks=[early_stopping(patience, verbose=False)])
        else:
            estimator.set_params(early_stopping_rounds=patience, eval_metric="mlogloss")
            fit_options.update(eval_set=[evaluated], verbose=False)
    estimator.fit(X, part.y, sample_weight=weights, **fit_options)
    return Model(backend, estimator, inputs, threads)
