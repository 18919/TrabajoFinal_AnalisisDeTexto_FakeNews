import csv, json
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textops import words, normalize, manual_tfidf

def write_csv(path,header,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f); writer.writerow(header); writer.writerows(rows)

def analyze(texts,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    raw=Counter(w for t in texts for w in words(t)); norm=Counter(w for t in texts for w in normalize(t))
    top=raw.most_common(20)
    write_csv(out/'top20.csv',['termino','frecuencia'],top)
    summary={'documentos_entrenamiento':len(texts),'tokens_originales':sum(raw.values()),'vocabulario_original':len(raw),'tokens_normalizados':sum(norm.values()),'vocabulario_normalizado':len(norm),'porcentaje_top20':100*sum(v for _,v in top)/max(1,sum(raw.values()))}
    (out/'corpus.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(); ax.loglog(range(1,len(raw)+1),sorted(raw.values(),reverse=True),label='Original'); ax.loglog(range(1,len(norm)+1),sorted(norm.values(),reverse=True),label='Porter + stopwords'); ax.set(xlabel='Rango',ylabel='Frecuencia',title='Distribución de Zipf (entrenamiento)'); ax.legend(); fig.tight_layout(); fig.savefig(out/'zipf.png',dpi=150); plt.close(fig)
    v=TfidfVectorizer(tokenizer=normalize,token_pattern=None,lowercase=False); X=v.fit_transform(texts)
    terms=v.get_feature_names_out(); order=v.idf_.argsort(); write_csv(out/'idf_extremos.csv',['tipo','termino','idf'],[(kind,terms[i],v.idf_[i]) for kind,ids in [('bajo',order[:10]),('alto',order[-10:][::-1])] for i in ids])
    sims=cosine_similarity(X[0],X).ravel(); indices=sims.argsort()[::-1]; write_csv(out/'similitud.csv',['indice_entrenamiento','coseno','texto'],[(int(i),float(sims[i]),texts[i]) for i in indices if i!=0][:5])
    mini=['news report news','news public report','public meeting']; vocab,idf,matrix=manual_tfidf(mini); write_csv(out/'tfidf_manual.csv',['documento',*vocab],[(t,*r) for t,r in zip(mini,matrix)]); (out/'ejemplo_normalizacion.txt').write_text(texts[0]+'\n\n'+' '.join(normalize(texts[0])),encoding='utf-8')
