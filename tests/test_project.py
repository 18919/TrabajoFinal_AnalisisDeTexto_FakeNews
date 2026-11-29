import csv, math, tempfile, unittest
from pathlib import Path
from dataset import load_isot, deduplicate, demo_rows
from textops import clean, normalize, stats, manual_tfidf
from models import build_models
from main import run, predict
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

class ProjectTests(unittest.TestCase):
    def test_clean(self): self.assertEqual(clean('LONDON (Reuters) - <b>News</b> https://a.com'),'News')
    def test_porter(self): self.assertEqual(normalize('running runs not'),['run','run','not'])
    def test_stats(self): self.assertEqual(len(stats('News! News?')),11); self.assertTrue(all(math.isfinite(v) for v in stats('')))
    def test_tfidf(self):
        corpus=['news news report','report meeting']; vocab,idf,m=manual_tfidf(corpus)
        v=TfidfVectorizer(tokenizer=normalize,token_pattern=None,lowercase=False,norm=None)
        a=v.fit_transform(corpus).toarray(); self.assertEqual(vocab,list(v.get_feature_names_out())); np.testing.assert_allclose(a,m)
    def test_duplicates(self): self.assertEqual(deduplicate([('Hello!',0),('hello',0),('bye',0),('bye',1)]),[('Hello!',0)])
    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('True.csv','Fake.csv'):
                with (Path(d)/name).open('w',newline='',encoding='utf8') as f:
                    w=csv.writer(f); w.writerow(['title','text']); w.writerow(['Title',name+' article'])
            self.assertEqual([y for _,y in load_isot(d)],[0,1])
    def test_fit_and_predict(self):
        rows=demo_rows(); x,y=zip(*rows)
        for name,m in build_models().items():
            with self.subTest(name=name): m.fit(list(x),list(y)); self.assertEqual(len(m.predict(list(x[:3]))),3)
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            r=run(demo_rows(),d,True); self.assertEqual(len(r),7)
            self.assertTrue((Path(d)/'zipf.png').exists()); self.assertTrue((Path(d)/'errores.csv').exists())
            p=predict(Path(d)/'modelo.joblib','Officials issued a report.'); self.assertEqual(p['modo'],'sintético'); self.assertTrue(0<=p['probabilidad_modelo_falsa']<=1)
if __name__=='__main__': unittest.main()
