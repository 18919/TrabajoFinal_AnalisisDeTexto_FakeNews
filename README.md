# FakeNewsLab 2.0

**Detección automática de noticias falsas mediante TF-IDF, características estadísticas y aprendizaje automático.**

Proyecto final de Análisis y Procesamiento Inteligente de Textos (APIT), Facultad de Ingeniería, UNAM, semestre 2027-I, grupo 1.

## Integrantes

- Cano Vázquez Axel Zaid
- Urbano Meza Joseph Gael

## Descripción

Prototipo de clasificación binaria de noticias en inglés. Compara siete configuraciones de aprendizaje supervisado y estudia si añadir once indicadores estadísticos y estilométricos a TF-IDF mejora el F1 macro de la regresión logística. Incluye normalización Porter, distribución de Zipf, espacio vectorial, TF-IDF y similitud coseno. No es un verificador factual.

## Resultados experimentales

Corpus ISOT: 44,898 registros originales; 38,826 tras depuración; 31,060 de entrenamiento y 7,766 de prueba. Partición estratificada 80/20, semilla 42. El piloto utilizó 2,000 documentos (1,600/400).

| Modelo | F1 macro piloto | F1 macro completo |
|---|---:|---:|
| Clase mayoritaria | 0.3506 | 0.3502 |
| Naive Bayes + TF-IDF | 0.9288 | 0.9464 |
| SVM + TF-IDF | 0.9646 | 0.9887 |
| Regresión logística + TF | 0.9672 | 0.9855 |
| Regresión logística + TF-IDF | 0.9519 | 0.9813 |
| Regresión logística + estadísticas | 0.8635 | 0.8732 |
| Regresión logística híbrida | 0.9368 | 0.9850 |

El modelo híbrido mejora 0.364 puntos porcentuales frente a la regresión logística con TF-IDF en la prueba completa, pero no en el piloto. SVM obtiene el mayor F1 macro en la corrida completa. El contraste pareado exploratorio del reporte (McNemar bilateral, p = 0.0358) compara errores de clasificación; no demuestra generalización ni superioridad universal.

![Comparación de modelos](resultados_isot/comparacion.png)

![Matriz de confusión del modelo híbrido](resultados_isot/confusion_lr_hibrido.png)

## Instalación (Windows CMD)

Se requiere Python 3.11 y Git para clonar el repositorio. También puede descargarse el código mediante Code > Download ZIP.

```cmd
git clone https://github.com/18919/TrabajoFinal_AnalisisDeTexto_FakeNews.git
cd TrabajoFinal_AnalisisDeTexto_FakeNews
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Las ocho pruebas automatizadas se ejecutaron correctamente en el equipo experimental. No se requiere GPU, spaCy ni PyTorch. Si una política de seguridad bloquea bibliotecas, consultar al administrador o usar un entorno autorizado.

## Dataset y ejecución

Descargar [ISOT Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) y extraer `Fake.csv` y `True.csv` en `data/isot/`. Los datos originales no se redistribuyen en este repositorio.

```cmd
python main.py demo
python main.py train --limit 2000 --output resultados_piloto
python main.py train --output resultados_isot
python gui.py
```

El modo demo usa textos sintéticos y solo verifica el funcionamiento técnico. Los dos comandos `train` usan noticias reales etiquetadas. Para evitar sobrescribir las evidencias publicadas, se puede elegir otra carpeta con `--output`.

En la interfaz seleccionar `resultados_isot/modelo.joblib` y pegar el título y cuerpo de una noticia en inglés, no una URL. El modelo serializado se genera localmente durante el entrenamiento. No cargar archivos Joblib de fuentes desconocidas.

## Organización

| Archivo o carpeta | Función |
|---|---|
| `main.py` | Entrenamiento, evaluación y predicción |
| `dataset.py` | Carga y deduplicación |
| `textops.py` | Limpieza, Porter y estadísticas |
| `models.py` | Siete configuraciones de clasificación |
| `analysis_corpus.py` | Zipf, TF-IDF y similitud coseno |
| `gui.py` | Interfaz gráfica |
| `tests/` | Pruebas automatizadas |
| `resultados_isot/` | Resultados agregados del entrenamiento completo |
| `resultados_piloto/` | Resultados del piloto |
| `resultados_demo/` | Resultados sintéticos, sin validez científica |

## Entorno y reproducibilidad

AMD Ryzen 5 3600 (6 núcleos, 12 hilos), 16 GB RAM, Windows 11 Pro, Python 3.11.9 y scikit-learn 1.9.1. Entrenamiento en CPU. La GPU disponible (GTX 1660) no fue necesaria. Los archivos `configuracion.json` y `metricas.csv` documentan las ejecuciones. El entrenamiento genera también predicciones, errores y modelos locales; estos archivos no se publican porque contienen texto original o modelos serializados.

## Limitaciones

- ISOT contiene diferencias editoriales entre fuentes y posibles casi duplicados; el rendimiento interno puede sobreestimar la generalización.
- La salida logística no se calibró independientemente y no representa una probabilidad factual de verdad.
- En las pruebas cualitativas, un texto periodístico recibió etiqueta verdadera (puntaje de falsedad 7.4 %) y un texto satírico también recibió etiqueta verdadera (47.6 %). Son ejemplos ilustrativos, no una evaluación externa representativa.
- Se requiere contrastar afirmaciones con fuentes independientes y revisión humana.

## Referencias principales

- ISOT Research Lab, University of Victoria: [Fake News Detection Datasets](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/).
- M. F. Porter, *An algorithm for suffix stripping*, 1980.
- G. Salton y C. Buckley, *Term-weighting approaches in automatic text retrieval*, 1988.
- H. Ahmed, I. Traoré y S. Saad, *Detection of online fake news using n-gram analysis and machine learning techniques*, 2017.
