import argparse, json, time, platform, sys
from pathlib import Path
import numpy as np
import joblib
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from dataset import load_isot, deduplicate, demo_rows
from models import build_models
from analysis_corpus import analyze, write_csv, plt
from textops import clean

def run(rows,out,demo=False,limit=None,seed=42):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    original=len(rows); rows=deduplicate(rows); unique=len(rows)
    if limit and limit<len(rows): rows,_=train_test_split(rows,train_size=limit,stratify=[y for _,y in rows],random_state=seed)
    texts=[t for t,y in rows]; labels=[y for t,y in rows]
    xtr,xte,ytr,yte=train_test_split(texts,labels,test_size=.2,stratify=labels,random_state=seed)
    meta={'tipo':'SINTETICO: NO VALIDEZ CIENTIFICA' if demo else 'ISOT','original':original,'tras_deduplicacion':unique,'utilizados':len(rows),'entrenamiento':len(xtr),'prueba':len(xte),'semilla':seed,'python':sys.version,'sklearn':sklearn.__version__,'sistema':platform.platform(),'procesador':platform.processor()}
    (out/'configuracion.json').write_text(json.dumps(meta,indent=2),encoding='utf-8'); print(json.dumps(meta,indent=2),flush=True)
    analyze(xtr,out)
    results=[]; predictions=[]
    for name,model in build_models(seed).items():
        start=time.perf_counter(); model.fit(xtr,ytr); train_s=time.perf_counter()-start
        start=time.perf_counter(); p=model.predict(xte); pred_s=time.perf_counter()-start
        scores=model.decision_function(xte) if hasattr(model,'decision_function') else model.predict_proba(xte)[:,1]
        r=[name,accuracy_score(yte,p),precision_score(yte,p,average='macro',zero_division=0),recall_score(yte,p,average='macro',zero_division=0),f1_score(yte,p,average='macro',zero_division=0),roc_auc_score(yte,scores),train_s,pred_s]
        results.append(r); print(f'{name}: F1 macro={r[4]:.4f}; entrenamiento={train_s:.3f}s',flush=True)
        predictions.extend((name,i,y,int(z),t) for i,(t,y,z) in enumerate(zip(xte,yte,p)))
        fig,ax=plt.subplots(); ConfusionMatrixDisplay(confusion_matrix(yte,p,labels=[0,1]),display_labels=['Verdadera','Falsa']).plot(ax=ax,colorbar=False); ax.set_title(name+(' (sintético)' if demo else '')); fig.tight_layout(); fig.savefig(out/f'confusion_{name}.png',dpi=150); plt.close(fig)
        if name=='lr_hibrido': joblib.dump({'model':model,'demo':demo},out/'modelo.joblib')
    write_csv(out/'metricas.csv',['modelo','accuracy','precision_macro','recall_macro','f1_macro','auc_roc','entrenamiento_s','inferencia_s'],results)
    write_csv(out/'predicciones.csv',['modelo','id_prueba','real','prediccion','texto'],predictions)
    write_csv(out/'errores.csv',['modelo','id_prueba','real','prediccion','texto'],[r for r in predictions if r[2]!=r[3]])
    m={r[0]:r[4] for r in results}; delta=m['lr_hibrido']-m['lr_tfidf']; (out/'ablacion.json').write_text(json.dumps({'f1_tfidf':m['lr_tfidf'],'f1_estadisticas':m['lr_estadisticas'],'f1_hibrido':m['lr_hibrido'],'delta_f1':delta,'interpretacion':'comparacion descriptiva; no prueba de significancia'},indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(9,4)); ax.barh([r[0] for r in results],[r[4] for r in results]); ax.set(xlim=(0,1),xlabel='F1 macro',title='Comparación de modelos'+(' — datos sintéticos' if demo else ' — ISOT')); fig.tight_layout(); fig.savefig(out/'comparacion.png',dpi=150); plt.close(fig)
    return results

def predict(path,text):
    bundle=joblib.load(path); model=bundle['model']; p=model.predict_proba([clean(text)])[0]; return {'modo':'sintético' if bundle['demo'] else 'ISOT','etiqueta':'Falsa' if p[1]>=.5 else 'Verdadera','probabilidad_modelo_falsa':float(p[1]),'advertencia':'Estimación textual, no verificación factual.'}

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    d=sub.add_parser('demo'); d.add_argument('--output',default='resultados_demo')
    t=sub.add_parser('train'); t.add_argument('--data',default='data/isot'); t.add_argument('--output',default='resultados_isot'); t.add_argument('--limit',type=int); t.add_argument('--seed',type=int,default=42)
    q=sub.add_parser('predict'); q.add_argument('--model',required=True); q.add_argument('--text',required=True)
    a=p.parse_args()
    if a.cmd=='demo': run(demo_rows(),a.output,True)
    elif a.cmd=='train': run(load_isot(a.data),a.output,limit=a.limit,seed=a.seed)
    else: print(json.dumps(predict(a.model,a.text),ensure_ascii=False,indent=2))
if __name__=='__main__': main()
