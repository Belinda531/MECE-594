def suggested_params(trial, backend):
    params = {"learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
              "subsample": trial.suggest_float("subsample", 0.65, 1.0)}
    if backend == "lightgbm":
        params["num_leaves"] = trial.suggest_int("num_leaves", 4, 31)
    else:
        depth = "depth" if backend == "catboost" else "max_depth"
        params[depth] = trial.suggest_int(depth, 2, 6)
    penalty = "l2_leaf_reg" if backend == "catboost" else "reg_lambda"
    params[penalty] = trial.suggest_float(penalty, 0.1, 10., log=True)
    return params
