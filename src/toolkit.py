###librerias 
import os
import random
import mlflow
from contextlib import contextmanager
from sklearn.base import is_classifier
from sklearn.model_selection import StratifiedKFold, KFold, learning_curve



### Ejercicio 2: preparación de secuencias para la LSTM
####
import numpy as np

def crear_secuencias(datos, ventana=12):

    """
    Recibe:
    - datos: array de NumPy de forma (n, 1) con la serie temporal
      (ya escalada, si corresponde).
    - ventana: cantidad de observaciones anteriores que forman cada
      entrada (12 por defecto, es decir, un año de datos mensuales).

    Devuelve:
    - X: array de forma (n - ventana, ventana), una fila por ventana.
    - y: array de forma (n - ventana,), con la observación que sigue
      a cada ventana.

    """

    X = []
    y = []

    for i in range(ventana, len(datos)):

        # Las 'ventana' observaciones anteriores
        X.append(datos[i-ventana:i, 0])

        # La observación siguiente
        y.append(datos[i, 0])

    return np.array(X), np.array(y)

### Ejercicio 10 - Proyecto Integrador - Preprocesamiento de datos

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from typing import Any, List

# Cuando un dataset contiene variables de distinto tipo (numéricas y categóricas),
# cada tipo requiere un tratamiento diferente:
# - Las numéricas se imputan (por defecto con la mediana) y se estandarizan.
# - Las categóricas se imputan con la categoría más frecuente y se codifican en variables binarias (One-Hot).
# ColumnTransformer permite aplicar cada flujo a su subconjunto de columnas y unir todo en una sola matriz.
# Al encapsularlo dentro de un Pipeline junto con el modelo, evitamos el Data Leakage durante la validación cruzada.

def preprocesamiento_nulos(
    estimador: Any,
    num_median: list[str] | None = None,
    num_zero: list[str] | None = None,
    cat_freq: list[str] | None = None,
    cat_constant: list[str] | None = None
) -> Pipeline:

    transformers = []

    if num_median:
        transformers.append(("num_median", Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler())
        ]), num_median))

    if num_zero:
        transformers.append(("num_zero", Pipeline([
            ("imputar", SimpleImputer(strategy="constant", fill_value=0)),
            ("escalar", StandardScaler())
        ]), num_zero))
##num_zero ojo: reemplaza cada dato faltante por un 0 fijo (pensado para conteos o superficies donde la ausencia significa "no tiene", como metros de garaje; 
##sin embargo, no sirve para años como GarageYrBlt porque mete un 0 frente a valores tipo 2000.
    if cat_freq:
        transformers.append(("cat_freq", Pipeline([
            ("imputar", SimpleImputer(strategy="most_frequent")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), cat_freq))

    if cat_constant:
        transformers.append(("cat_constant", Pipeline([
            ("imputar", SimpleImputer(strategy="constant", fill_value="Ninguno")),
            ("codificar", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), cat_constant))
##cat_constant: Igual que cat_freq, salvo que los faltantes se reemplazan por el texto literal "Ninguno" en vez de la moda. 
##Esto preserva la ausencia como una categoría propia antes de aplicar One-Hot (es útil cuando no tener dato informa algo, por ejemplo que la vivienda no tiene piscina o sótano).

    preproceso = ColumnTransformer(transformers, remainder="drop")

    modelo = Pipeline([
        ("preproceso", preproceso),
        ("modelo", estimador)
    ])

    return modelo

# Ponderación reutilizable para clasificadores que admiten
# sample_weight, pero no disponen del HP class_weight.
from sklearn.base import ClassifierMixin, BaseEstimator, clone
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted

class ClasificadorPonderable(ClassifierMixin, BaseEstimator):
    """Recibe un clasificador y una opción de ponderación; permite ajustarlo
    con o sin pesos de clases y devuelve predicciones del modelo entrenado.
    Usar con clasificadores que admiten sample_weight en fit()."""

    def __init__(self, estimador, balancear=False):
        self.estimador = estimador
        self.balancear = balancear

    def fit(self, X, y):
        # Cada ajuste parte de una copia sin entrenar.
        self.estimador_ = clone(self.estimador)

        if self.balancear:
            # Los pesos se calculan con y de este fold, no con todo el dataset.
            pesos = compute_sample_weight(class_weight="balanced", y=y)
            self.estimador_.fit(X, y, sample_weight=pesos)
        else:
            self.estimador_.fit(X, y)

        self.classes_ = self.estimador_.classes_
        self.n_features_in_ = self.estimador_.n_features_in_
        return self

    def predict(self, X):
        check_is_fitted(self, "estimador_")
        return self.estimador_.predict(X)

    def predict_proba(self, X):
        check_is_fitted(self, "estimador_")
        return self.estimador_.predict_proba(X)

##Ejercicio 6
def plot_learning_curves(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy",
    titulo=None,
    eje=None,
    random_state=42,
    n_jobs=1
):
    if is_classifier(model):
        particion_folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    else:
        particion_folds = KFold(n_splits=cv, shuffle=True, random_state=random_state)

    proporciones = np.linspace(0.1, 1.0, 6)
    cantidad_casos, puntaje_entrenamiento, puntaje_validacion = learning_curve(
        model, X, y, cv=particion_folds, train_sizes=proporciones, scoring=scoring, n_jobs=n_jobs
    )

    if scoring.startswith("neg_"):
        puntaje_entrenamiento = -puntaje_entrenamiento
        puntaje_validacion = -puntaje_validacion
        nombre_metrica = scoring.replace("neg_", "").upper()
        brecha = puntaje_validacion.mean(axis=1) - puntaje_entrenamiento.mean(axis=1)
        etiqueta_eje = f"{nombre_metrica} (menor es mejor)"
    else:
        nombre_metrica = scoring
        brecha = puntaje_entrenamiento.mean(axis=1) - puntaje_validacion.mean(axis=1)
        etiqueta_eje = f"{nombre_metrica} (mayor es mejor)"

    tabla = pd.DataFrame({
        "n_entrenamiento": cantidad_casos,
        "train_media": puntaje_entrenamiento.mean(axis=1),
        "train_desvio": puntaje_entrenamiento.std(axis=1),
        "valid_media": puntaje_validacion.mean(axis=1),
        "valid_desvio": puntaje_validacion.std(axis=1),
        "brecha": brecha
    })

    if eje is None:
        fig, eje = plt.subplots(figsize=(6, 4))

    eje.plot(tabla["n_entrenamiento"], tabla["train_media"], "o-", label="Entrenamiento")
    eje.fill_between(tabla["n_entrenamiento"], tabla["train_media"] - tabla["train_desvio"], tabla["train_media"] + tabla["train_desvio"], alpha=0.15)
    eje.plot(tabla["n_entrenamiento"], tabla["valid_media"], "o-", label="Validación")
    eje.fill_between(tabla["n_entrenamiento"], tabla["valid_media"] - tabla["valid_desvio"], tabla["valid_media"] + tabla["valid_desvio"], alpha=0.15)

    eje.set_xlabel("Cantidad de casos de entrenamiento")
    eje.set_ylabel(etiqueta_eje)
    eje.set_title(titulo)
    eje.grid(alpha=0.3)
    eje.legend()

    return tabla


##Para evaluar y explicar los modelos
##librerías para evaluate_model y explain_model: 
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate       ##librería para evaluate_model
from sklearn.inspection import permutation_importance    ##librería para explain_model
from typing import Union, List, Dict, Any


#Ejercicio 4, 7 y 8 - Evaluación del modelo

# X: Contiene las columnas explicativas (las características o features) de los datos, 
# como tamaño de la casa, antigüedad o barrio. No contiene la respuesta. 
# y (Series): Es la etiqueta (target). Es la columna única que nuestro modelo va a intentar predecir
# model: Es el algoritmo de Machine Learning que queremos entrenar para que aprenda la relación matemática entre X y la etiqueta y
# k (Folds): Cantidad de veces que vamos a partir nuestro set de datos. Si k=5, dividimos el set en 5 partes. Entrenamos con 4 y evaluamos con 1.

def evaluate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    metrics: List[str],
    k: int = 5
) -> pd.DataFrame:
    # Usamos 'n_jobs=-1' porque es más rápido
    scores = cross_validate(model, X, y, scoring=metrics, cv=k, n_jobs=-1)
    resultados = []

    # Recorremos cada métrica solicitada (por ejemplo: ['neg_root_mean_squared_error'])
    for metric in metrics:
        raw_scores = scores[f"test_{metric}"]

        # ¿Por qué este 'if' con 'neg_'?
        # Scikit-learn tiene la regla de que "más alto siempre es mejor". Como los errores (RMSE)
        # son mejores cuanto más bajos, sklearn los calcula con signo negativo (-25000 en vez de 25000).
        # Para mostrar números reales y legibles a los profesores, les cambiamos el signo de vuelta a positivo.
        if metric.startswith("neg_"):
            media = -raw_scores.mean()
            desvio = raw_scores.std()
            nombre_mostrar = metric.replace("neg_", "")
        else:
            media = raw_scores.mean()
            desvio = raw_scores.std()
            nombre_mostrar = metric

        # Guardamos todo de forma limpia en un diccionario
        resultados.append({
            "Metrica": nombre_mostrar,
            "Media": media, 
            "Desvio": desvio
        })

    # Lo transformamos a un DataFrame de pandas para que quede lindo como tabla de reporte
    return pd.DataFrame(resultados)

#Ejercicio 7 - Explicación del modelo por permutación de variable

def explain_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
    scoring: str = 'neg_root_mean_squared_error'
) -> pd.Series:
    # EXPLICACIÓN SENCILLA DE LA PERMUTACIÓN DE VARIABLES:
    # ¿Cómo sabemos si una variable (ej. 'cantidad_baños') es importante?
    # Fácil: Agarramos esa columna en nuestros datos de testeo ('X_test') y desordenamos sus filas al azar.
    # Dejamos todas las demás columnas perfectas. Si el modelo se vuelve loco y comete muchos errores al predecir 'y_test',
    # significa que esa columna era re importante. Si el error casi no cambia, daba igual.
    
    resultado_permutacion = permutation_importance(
        model,
        X_test,
        y_test,
        scoring =scoring,
        n_repeats=n_repeats, # Repetimos el proceso varias veces para tener estabilidad estadística
        random_state=random_state, # Semilla fija para que si ejecutás de nuevo, te dé exactamente lo mismo
        n_jobs=-1
    )

    # Guardamos los resultados promedio en una Serie de pandas indexada con los nombres de nuestras columnas
    importancias_medias = pd.Series(resultado_permutacion.importances_mean, index=X_test.columns)
    importancias_ordenadas = importancias_medias.sort_values(ascending=False)

    # Mostramos por consola un resumen textual rápido para control
    print("Resumen: Importancia de Variables (Orden Descendente)")
    print(importancias_ordenadas)
   
    # Retornamos la serie ordenada para que podamos usarla en celdas posteriores o comparaciones
    return importancias_ordenadas

#Ejercicio 7 - Explicación del modelo (GRAFICO)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt #librería para graficar

# Cuando entrenamos dos modelos diferentes (ej. una Regresión Lineal y un Random Forest),
# cada uno le dará importancia a cosas distintas. Este gráfico sirve para contrastarlos
# directamente poniendo barras de colores una al lado de la otra para cada variable.

def plot_modelos(
    imp_modelo1: pd.Series,
    imp_modelo2: pd.Series,
    nombre_modelo1: str = "Modelo A",
    nombre_modelo2: str = "Modelo B",
    color_modelo1: str = "#e37222",
    color_modelo2: str = "#1f4e78",
    titulo: str = "Comparación de Importancia de Variables",
    xlabel: str = "Pérdida de rendimiento (Aumento en la métrica de error)",
    figsize: tuple[int, int] = (11, 7)
) -> None:
    
    # 1. Unimos las dos series usando pandas. Si el Modelo 1 encontró variables que el 
    # Modelo 2 no usó (o viceversa), pandas automáticamente las alinea gracias a sus índices.
    df_importancias = pd.DataFrame({
        nombre_modelo1: imp_modelo1,
        nombre_modelo2: imp_modelo2
    })

    # 2. Ordenamiento inteligente:
    # Para que el gráfico no sea un lío visual desordenado, calculamos un promedio de importancia
    # entre ambos modelos. Ordenamos las variables según ese promedio para que las más irrelevantes
    # queden abajo y las más clave queden arriba.
    df_importancias['promedio'] = df_importancias.mean(axis=1)
    df_importancias = df_importancias.sort_values(by='promedio', ascending=True).drop(columns=['promedio'])

    # 3. Creación del lienzo (figura)
    fig, ax = plt.subplots(figsize=figsize)

    # Marcamos las posiciones numéricas en el eje vertical (Y) para cada variable
    ind = np.arange(len(df_importancias))
    ancho_barra = 0.35 # Modificamos el grosor para que entren ambas barras cómodas por variable

    # Barra del Modelo 2 (la dibujamos desplazada hacia arriba en el eje Y)
    ax.barh(
        ind + ancho_barra/2,
        df_importancias[nombre_modelo2],
        ancho_barra,
        label=nombre_modelo2,
        color=color_modelo2,
        edgecolor='black',
        alpha=0.9
    )

    # Barra del Modelo 1 (la dibujamos desplazada hacia abajo en el eje Y)
    ax.barh(
        ind - ancho_barra/2,
        df_importancias[nombre_modelo1],
        ancho_barra,
        label=nombre_modelo1,
        color=color_modelo1,
        edgecolor='black',
        alpha=0.9
    )

    # Añadimos textos explicativos al gráfico para la presentación a los profes
    ax.set_yticks(ind)
    ax.set_yticklabels(df_importancias.index, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_title(titulo, fontsize=13, fontweight='bold', pad=15)
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(axis='x', linestyle='--', alpha=0.5) # Rejilla de guía para los ojos

    plt.tight_layout()
    plt.show()

##Ejercicio 10 -- preprocesamiento
def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

@contextmanager
def track_run(nombre: str, params: dict[str, Any] | None = None,
              tags: dict[str, Any] | None = None):
    with mlflow.start_run(run_name=nombre) as run:
        if params:
            mlflow.log_params(params)
        if tags:
            mlflow.set_tags(tags)
        yield run

def auditar_variables(dataframe):
    resumen = []
    for col in dataframe.columns:
        dtype = str(dataframe[col].dtype)
        nulos = dataframe[col].isna().sum()
        pct_nulos = (nulos / len(dataframe)) * 100
        unicos = dataframe[col].nunique()

        if pd.api.types.is_numeric_dtype(dataframe[col]):
            if 'id' in col.lower():
                rol = "Identificador (Excluir)"
            elif unicos <= 10:
                rol = "Cuantitativa discreta / Posible categórica"
            else:
                rol = "Cuantitativa continua"
        else:
            rol = "Cualitativa (Nominal/Ordinal)"

        ejemplo = dataframe[col].dropna().iloc[0] if nulos < len(dataframe) else None
        resumen.append({
            'Variable': col,
            'Tipo_Pandas': dtype,
            'Rol_Analitico': rol,
            'Nulos': nulos,
            'Pct_Nulos': pct_nulos,
            'Valores_Unicos': unicos,
            'Ejemplo': ejemplo
        })
    return pd.DataFrame(resumen)
