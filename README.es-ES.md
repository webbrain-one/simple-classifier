

# Clasificador de Imágenes

[中文](README_CN.md) | Inglés

Un sistema tradicional de clasificación de imágenes basado en aprendizaje automático que soporta múltiples métodos de extracción de características y algoritmos de clasificación.

## Características

### Extracción de Características

| Tipo | Método | Descripción |
|------|--------|-------------|
| Keypoint | SIFT | Transformada de Características Invariante a la Escala |
| Dense | HOG | Histograma de Gradientes Orientados |
| Dense | LBP | Patrones Binarios Locales Multiescala |
| **Fused** | fused | Histograma de Gradientes Orientados + Patrones Binarios Locales + Histograma de Color |
| Fused | hog_lbp | Histograma de Gradientes Orientados + Patrones Binarios Locales |
| Fused | hog_color | Histograma de Gradientes Orientados + Histograma de Color |

### Clasificadores

| Clasificador | Características |
|------------|----------|
| SVM | Soporta núcleos lineales, RBF y polinomiales |
| Random Forest | Método de ensemble, rendimiento robusto |
| XGBoost | Boosting de gradientes de vanguardia |
| KNN | Línea base simple |

### Precisión en CIFAR-10

| Característica | SVM-rbf | XGBoost |
|---------|---------|---------|
| HOG | 50.7% | 47.1% |
| **Fused** | **53.9%** | **51.8%** |

## Instalación

```bash
pip install -r requirements.txt

# macOS requiere libomp (dependencia de XGBoost)
brew install libomp
```

## Uso

### Línea de Comandos

```bash
# Ejecutar pipeline completo
python main.py all -m 500

# Especificar tipos de características
python main.py all -f fused hog lbp -m 500

# Especificar clasificadores
python main.py all -m 500 -c xgboost svm

# Guardar resultados en base de datos
python main.py all -m 500 --save-to-db

# Ejecución paso a paso
python main.py extract -m 500    # Extraer características
python main.py train -m 500      # Entrenar modelos
python main.py classify -m 500   # Evaluar modelos

# Visualizar resultados
python main.py visualize <experiment_id>
```

### API de Python

```python
from src.classifier import ImageClassifier

# Crear clasificador
clf = ImageClassifier('fused')  # Opciones: fused, hog, lbp, sift

# Entrenar
clf.train_all(max_samples=500)

# Predecir
import cv2
image = cv2.imread('test.jpg')
result = clf.predict_class(image, classifier_type='xgboost')
print(f'Clase: {result}')

# Evaluar
correct, total = clf.evaluate(classifier_type='svm', kernel='rbf', max_samples=100)
print(f'Precisión: {correct}/{total} = {correct/total*100:.1f}%')
```

## Estructura del Proyecto

```
simple-classifier/
├── config/
│   └── settings.py        # Configuración
├── src/
│   ├── classifier.py      # Clasificador principal
│   ├── features/
│   │   └── extractor.py   # Extracción de características
│   ├── database/          # Operaciones de base de datos
│   └── visualization/     # Visualización
├── data/
│   ├── train_set/         # Datos de entrenamiento
│   └── test_set/          # Datos de prueba
├── models/                # Modelos guardados
├── main.py
└── requirements.txt
```

## Formato de Datos

```
data/
├── train_set/
│   ├── airplane/
│   │   ├── airplane (1).png
│   │   └── ...
│   ├── automobile/
│   └── ...
└── test_set/
    └── ...
```

### Fuente de Datos

Este proyecto utiliza el conjunto de datos [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) para clasificación de imágenes. CIFAR-10 consiste en:

- 60,000 imágenes a color de 32x32 píxeles en 10 clases
- 50,000 imágenes de entrenamiento y 10,000 imágenes de prueba
- Clases: avión, automóvil, ave, gato, ciervo, perro, rana, caballo, barco, camión

Descargar y extraer el conjunto de datos:

```bash
# Descargar desde la fuente oficial
wget https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar -xzf cifar-10-python.tar.gz

# O usar el script proporcionado para convertir a archivos de imagen
python scripts/prepare_cifar10.py
```

> **Nota**: El directorio `data/` no está incluido en el repositorio. Por favor, descargue el conjunto de datos por separado.

## Configuración

Edite `config/settings.py`:

```python
# Parámetros del clasificador
CLASSIFIER_PARAMS = {
    'svm': {'C': 10.0, 'gamma': 'scale'},
    'random_forest': {'n_estimators': 200, 'max_depth': 20},
    'xgboost': {'n_estimators': 200, 'max_depth': 8},
    'knn': {'n_neighbors': 10},
}

# Tamaño del vocabulario
VOCABULARY_SIZE = 200
```

## Notas

- Para imágenes pequeñas (p. ej., CIFAR-10 de 32x32), use las características `fused` o `hog`
- Las características de puntos clave (SIFT) funcionan mal con imágenes pequeñas
- El almacenamiento en base de datos está desactivado de forma predeterminada; use `--save-to-db` para habilitarlo

## Licencia

MIT
