import csv, random, re
from pathlib import Path
from collections import defaultdict
from textops import clean, words

def load_isot(path):
    rows=[]
    for filename,label in [('True.csv',0),('Fake.csv',1)]:
        with (Path(path)/filename).open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            if not {'title','text'} <= set(reader.fieldnames or []): raise ValueError(f'{filename}: faltan title/text')
            for row in reader:
                body=clean(row.get('text') or '')
                title=clean(row.get('title') or '')
                rows.append((title+' '+body,label))
    return rows

def deduplicate(rows):
    groups=defaultdict(list)
    for text,label in rows:
        key=' '.join(words(text))
        if key: groups[key].append((text,label))
    return [v[0] for v in groups.values() if len({x[1] for x in v})==1]

def demo_rows():
    # Synthetic examples solely for functional testing.
    rng=random.Random(42); rows=[]
    topics=['school','bridge','library','hospital','park','museum','station','market']
    for label in (0,1):
        for i in range(80):
            topic=rng.choice(topics); num=rng.randint(10000,99999)
            phrase=('Officials published a report and scheduled a public meeting' if label==0 else 'SHOCKING secret claim!! Share before they delete this')
            rows.append((f'{phrase} about {topic}. Reference {num}.',label))
    # Add unique alphabetic identifiers so word-only deduplication does not collapse examples.
    return [(t+f' code{chr(97+i//26)}{chr(97+i%26)}',y) for i,(t,y) in enumerate(rows)]
