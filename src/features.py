from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import PowerTransformer, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix


def build_preprocessor(num_cols, cat_cols):
    num_pipeline = Pipeline([
        ('scaler', PowerTransformer(method='yeo-johnson')),
    ])
    cat_pipeline = Pipeline([
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=True))
    ])
    return ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])


def _vectorizer(config):
    # YAML has no tuple type, so ngram_range arrives as a list; sklearn requires a tuple.
    config = dict(config)
    if 'ngram_range' in config:
        config['ngram_range'] = tuple(config['ngram_range'])
    return TfidfVectorizer(**config)


def build_tfidf(word_config, char_config):
    return _vectorizer(word_config), _vectorizer(char_config)


def create_features(X, preprocessor, tfidf_word, tfidf_char, fit=True):
    if fit:
        X_processed = preprocessor.fit_transform(X)
        tw = tfidf_word.fit_transform(X['comment'])
        tc = tfidf_char.fit_transform(X['comment'])
    else:
        X_processed = preprocessor.transform(X)
        tw = tfidf_word.transform(X['comment'])
        tc = tfidf_char.transform(X['comment'])
    return hstack([csr_matrix(X_processed), tw, tc])
