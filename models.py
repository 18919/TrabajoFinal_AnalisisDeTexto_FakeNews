import numpy as np
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from textops import normalize, tokenize, stats

def stats_matrix(texts): return np.asarray([stats(t) for t in texts],dtype=float)

def tfidf(): return TfidfVectorizer(tokenizer=normalize,token_pattern=None,lowercase=False,ngram_range=(1,2),min_df=2,max_features=30000)

def features(): return Pipeline([('extract',FunctionTransformer(stats_matrix,validate=False)),('scale',StandardScaler())])

def build_models(seed=42):
    def lr(): return LogisticRegression(max_iter=1000,random_state=seed,solver='liblinear')
    return {
        'mayoritaria':Pipeline([('tfidf',tfidf()),('clf',DummyClassifier(strategy='most_frequent'))]),
        'nb_tfidf':Pipeline([('tfidf',tfidf()),('clf',MultinomialNB())]),
        'svm_tfidf':Pipeline([('tfidf',tfidf()),('clf',LinearSVC(random_state=seed))]),
        'lr_tf':Pipeline([('tf',CountVectorizer(tokenizer=normalize,token_pattern=None,lowercase=False,ngram_range=(1,2),min_df=2,max_features=30000)),('clf',lr())]),
        'lr_tfidf':Pipeline([('tfidf',tfidf()),('clf',lr())]),
        'lr_estadisticas':Pipeline([('stats',features()),('clf',lr())]),
        'lr_hibrido':Pipeline([('union',FeatureUnion([('tfidf',tfidf()),('stats',features())])),('clf',lr())]),
    }
