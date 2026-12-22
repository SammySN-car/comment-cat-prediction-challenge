from sklearn.linear_model import LogisticRegression

from src.data import prepare_data
from src.features import build_preprocessor, build_tfidf, create_features
from src.utils import load_config
from tests.conftest import make_frame

CONFIG = load_config("config.yaml")


def _small(cfg):
    return {**cfg, "min_df": 1, "max_features": 200}


def test_build_tfidf_accepts_yaml_lists():
    word, char = build_tfidf(CONFIG["tfidf"]["word"], CONFIG["tfidf"]["char"])
    assert word.ngram_range == (1, 2) and char.ngram_range == (3, 5)


def test_create_features_train_and_test_share_columns():
    X, Y, test, cat_cols, num_cols = prepare_data(make_frame(), make_frame(n=8, with_label=False, seed=2))
    pre = build_preprocessor(num_cols, cat_cols)
    tw, tc = build_tfidf(_small(CONFIG["tfidf"]["word"]), _small(CONFIG["tfidf"]["char"]))
    Xf = create_features(X, pre, tw, tc, fit=True)
    Tf = create_features(test, pre, tw, tc, fit=False)
    assert Xf.shape[0] == len(X) and Tf.shape[0] == len(test)
    assert Xf.shape[1] == Tf.shape[1]
    LogisticRegression(max_iter=200).fit(Xf, Y).predict(Tf)


def test_linear_model_configs_construct_and_fit():
    # LogisticRegression dropped n_jobs in recent scikit-learn; a stale key in
    # config.yaml made build_lr raise TypeError before the first fold.
    from src.models.lr import build_lr
    from src.models.sgd import build_sgd
    from src.models.svm import build_svm

    X, Y, _, cat_cols, num_cols = prepare_data(make_frame(), make_frame(n=4, with_label=False))
    Xn = X[num_cols].to_numpy(dtype=float)
    for build, key in ((build_lr, "lr"), (build_sgd, "sgd"), (build_svm, "svm")):
        build(CONFIG["models"][key]).fit(Xn, Y)
