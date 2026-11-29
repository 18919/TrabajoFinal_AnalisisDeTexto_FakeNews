import re, html, math
from collections import Counter
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()
STOP = ENGLISH_STOP_WORDS - {'no','not','never','nor'}

def clean(text):
    text = html.unescape(str(text))
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text, flags=re.I)
    # Remove common Reuters dateline and explicit source marker in both classes.
    text = re.sub(r'^.{0,100}?\(Reuters\)\s*[-–—]?\s*', '', text, flags=re.I)
    text = re.sub(r'\bReuters\b', ' ', text, flags=re.I)
    return ' '.join(text.split())

def words(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())

def normalize(text):
    return [stemmer.stem(w) for w in words(text) if w not in STOP]

def tokenize(text):
    return words(text)

def stats(text):
    w = words(text); n = max(1,len(w)); c = Counter(w); chars=max(1,len(text))
    s=max(1,len(re.findall(r'[.!?]+',text)))
    return [math.log1p(len(w)),sum(map(len,w))/n,len(w)/s,len(c)/n,
            -sum(v/n*math.log2(v/n) for v in c.values()),sum(v==1 for v in c.values())/n,
            sum(x.isupper() for x in text)/chars,text.count('!')/chars,
            text.count('?')/chars,sum(x.isdigit() for x in text)/chars,
            sum(c[k] for k in ('not','no','never','nor'))/n]

def manual_tfidf(corpus):
    counts=[Counter(normalize(t)) for t in corpus]; vocab=sorted(set().union(*counts))
    idf={w:math.log((1+len(counts))/(1+sum(w in c for c in counts)))+1 for w in vocab}
    return vocab, idf, [[c[w]*idf[w] for w in vocab] for c in counts]
