# FakeNewsLab 2.0 — APIT

Prototipo de licenciatura: clasificación binaria de noticias en inglés mediante TF-IDF y características estadísticas, sin RoBERTa, spaCy, PyTorch ni GPU. No verifica hechos. Se conserva el tema del borrador, no su arquitectura neuronal.

## Windows CMD
Descomprime en una carpeta nueva, independiente de FakeNewsLab 1. Abre la carpeta FakeNewsLab2 en el Explorador (debe contener main.py), escribe `cmd` en la barra de direcciones y pulsa Enter. Ejecuta cada comando individualmente:

```
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python --version
python -m pip install -r requirements.txt
python -c "import sklearn, nltk, matplotlib; print('OK')"
python -m unittest discover -s tests -v
python main.py demo
```

Si Windows bloquea una DLL, no desactives políticas de seguridad; consulta al administrador o usa un entorno Linux autorizado. No se reutiliza el entorno virtual anterior. NLTK PorterStemmer y las stopwords de scikit-learn no requieren descargar recursos adicionales.

## Datos reales
Descarga manualmente el ZIP de https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset y extrae True.csv y Fake.csv en `data/isot/`. No mezcles datos de ejemplo y datos reales. La descarga puede requerir cuenta. No se incluyen los CSV reales.

```
python main.py train --data data/isot --limit 2000 --output resultados_piloto
```

Para el experimento completo, sin límite:

```
python main.py train --data data/isot --output resultados_isot
python gui.py
```

En la interfaz selecciona `resultados_isot/modelo.joblib`. También puedes usar terminal:

```
python main.py predict --model resultados_isot/modelo.joblib --text "Officials released a statement on Monday."
```

No cargues archivos joblib de fuentes desconocidas. Para el modo demo, selecciona `resultados_demo/modelo.joblib`; las predicciones sintéticas no tienen validez científica.

## Tres experimentos
1. Corpus: normalización Porter y stopwords (se preservan negaciones), distribución Zipf antes/después, top20, IDF extremos, TF-IDF manual de un corpus pequeño (sin normalización L2), ranking coseno de 5 documentos del entrenamiento.
2. Comparación: clase mayoritaria, Naive Bayes y SVM con TF-IDF, regresión logística con TF y TF-IDF. Mismo split estratificado 80/20, semilla 42; vocabulario e IDF ajustados exclusivamente en entrenamiento. Clasificación binaria: 0 verdadera, 1 falsa.
3. Ablación: regresión logística con solo TF-IDF, solo 11 indicadores de estilo/estadística y combinación. Se compara F1 macro, se guardan errores y tiempos de ajuste e inferencia. Los tiempos incluyen transformación; no son pruebas de latencia de producción. La comparación es descriptiva y no demuestra significancia estadística.

La limpieza retira HTML, URLs y marcas Reuters comunes; agrupa duplicados exactos por secuencia de palabras y excluye conflictos de etiquetas. No detecta todos los casi duplicados ni elimina todos los sesgos editoriales. El corpus ISOT puede ser fácil por diferencias de fuente: no extrapolar resultados a noticias actuales o fuentes distintas. No ajustar modelos en función de la prueba; si se desea ajustar hiperparámetros, crear validación separada. La salida probabilística logística no se ha calibrado independientemente.

## Archivos producidos
- configuracion.json: tamaño, semilla, versiones principales y entorno.
- corpus.json, top20.csv, zipf.png, ejemplo_normalizacion.txt, idf_extremos.csv, tfidf_manual.csv, similitud.csv.
- metricas.csv, comparacion.png, confusion_*.png, predicciones.csv, errores.csv, ablacion.json, modelo.joblib.

## Evidencias
`resultados_demo` y `demo_log.txt` corresponden a 160 textos sintéticos generados por el programa. El resultado alto se debe a patrones artificiales, no a capacidad real. `pruebas.txt` contiene resultados de unittest. No se ha entrenado ISOT aquí y la interfaz gráfica no se ha abierto en este entorno sin pantalla. Capturar en Windows el comando de entrenamiento real, sus salidas y la interfaz; conservar los CSV y gráficas originales. Para registrar dependencias: `python -m pip freeze > versiones.txt`.

## Cambios en el artículo
Conservar portada, problema, antecedentes, motivación y literatura pertinente. Reformular objetivo e hipótesis: evaluar si añadir estadísticas textuales a TF-IDF mejora F1 macro de regresión logística. Sustituir arquitectura RoBERTa, 24 características, calibración, SHAP y tres corpus por los experimentos efectivamente ejecutados. Agregar resultados reales, análisis de errores y limitaciones. No afirmar superioridad si el resultado no lo respalda. GitHub al final: código, README, pruebas y métricas agregadas; excluir .venv, modelos y datos originales si no se ha comprobado permiso de redistribución.
