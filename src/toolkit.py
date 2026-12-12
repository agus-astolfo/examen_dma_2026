# Importado de librerias y herramientas
import pandas as pd
from sklearn.model_selection import cross_validate

# Definición de función `evaluate_model()`
# nota: se utiliza la documentación oficial 
# para adaptar el código a nuestro problema.
def evaluate_model(model, X, y, metrics, k=5):
    """Recibe el modelo utilizado, las variables predictoras,
    la variable target, las métricas y la cantidad de folds.
    Devuelve media y desvío de cada métrica con k-fold."""

    scores = cross_validate(model, X, y, scoring=metrics, cv=k)
    # se debe hacer un for loop para poder reutilizar la funcion para ejercicios con distintas metricas
    resultados = [] 
    #lista vacia que va almacenando los resultados de cada iteración del for loop,
    # evita perder los resultados de las métricas anteriores por sobreescritura.
    for metric in metrics:
         #f-string porque cross_validate() devuelve un único diccionario
         # cuyas claves correspondientes a
         # las métricas de validación tienen el prefijo test_.
         media = scores[f"test_{metric}"].mean()
         desvio = scores[f"test_{metric}"].std()

         # Se elige la forma de diccionario porque es más fácil de convertir
         #  en dataframe de pandas
         resultados.append({"Metrica":metric, "Media": media, "Desvio":desvio})
    # Convertir la lista de diccionarios creados en un DataFrame de pandas
    tabla_resultados = pd.DataFrame(resultados)
    return tabla_resultados

###Ejercicio 7
##Preprocesamiento
##librerías para funcion 'crear_pipeline_estimador': 
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def crear_pipeline_estimador(
    estimador: Any,
    estrategia_imputacion: str = 'mean'
) -> Pipeline:
    """
    Crea un Pipeline de scikit-learn que encapsula un Imputador Estructural
    y el estimador de Machine Learning seleccionado.

    Esta estructura es clave para evitar fugas de información (data leakage)
    al entrenar modelos con validación cruzada, garantizando que el cómputo 
    de estadísticas de imputación se limite estrictamente a cada sub-pliegue.

    Parámetros:
    ----------
    estimador : Any
        Un regresor o clasificador compatible con la interfaz de scikit-learn.
    estrategia_imputacion : str, opcional
        Estrategia para rellenar los valores nulos ('mean', 'median', 'most_frequent', 'constant').
        Por defecto es 'mean'.

    Devuelve:
    --------
    Pipeline
        Un objeto Pipeline de scikit-learn configurado.
    """
    return Pipeline([
        ('imputer', SimpleImputer(strategy=estrategia_imputacion)),
        ('regressor', estimador)
    ])

##Para evaluar y explicar los modelos
##librerías para evaluate_model y explain_model: 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate
from sklearn.inspection import permutation_importance
from typing import Union, List, Dict, Any

def evaluate_model(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    metrics: List[str],
    k: int = 5
) -> pd.DataFrame:
    """
    Realiza Validación Cruzada K-Fold sobre un modelo o pipeline y calcula las métricas.
    
    Esta función detecta automáticamente métricas negativas de scikit-learn 
    (como 'neg_root_mean_squared_error') y las devuelve con signo positivo 
    para facilitar su interpretación.

    Parámetros:
    ----------
    model : Any
        Modelo de regresión de scikit-learn o un Pipeline que termine en un estimador.
    X : pd.DataFrame
        Variables predictoras de entrenamiento.
    y : pd.Series
        Variable objetivo (target).
    metrics : List[str]
        Lista de métricas de evaluación para cross_validate (ej. ['neg_root_mean_squared_error']).
    k : int, opcional
        Número de pliegues (folds) para la validación cruzada. Por defecto es 5.

    Devuelve:
    --------
    pd.DataFrame
        Un DataFrame con la media y el desvío estándar de cada métrica evaluada.
    """
    # Ejecutamos validación cruzada en paralelo utilizando todos los núcleos disponibles (-1)
    scores = cross_validate(model, X, y, scoring=metrics, cv=k, n_jobs=-1)
    resultados = []

    for metric in metrics:
        raw_scores = scores[f"test_{metric}"]

        # Corrección visual para métricas de pérdida (Scikit-Learn las calcula negativas por maximización)
        if metric.startswith("neg_"):
            media = -raw_scores.mean()
            desvio = raw_scores.std()
            nombre_mostrar = metric.replace("neg_", "")
        else:
            media = raw_scores.mean()
            desvio = raw_scores.std()
            nombre_mostrar = metric

        resultados.append({
            "Metrica": nombre_mostrar,
            "Media": media,
            "Desvio": desvio
        })

    return pd.DataFrame(resultados)


def explain_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
    color_barras: str = "#1f4e78"
) -> pd.Series:
    """
    Calcula y grafica la importancia de las variables utilizando permutación.
    
    Este método mide la pérdida de rendimiento (aumento del RMSE) del modelo entrenado 
    cuando se barajan aleatoriamente los valores de una columna, aislando su importancia 
    real sin importar la colinealidad o la tendencia al sobreajuste.

    Parámetros:
    ----------
    model : Any
        Modelo o Pipeline ya entrenado.
    X_test : pd.DataFrame
        Conjunto de datos de prueba para evaluar la permutación.
    y_test : pd.Series
        Etiquetas reales correspondientes al conjunto de prueba.
    n_repeats : int, opcional
        Número de veces que se permuta cada columna. Por defecto es 10.
    random_state : int, opcional
        Semilla de aleatoriedad para garantizar reproducibilidad. Por defecto es 42.
    color_barras : str, opcional
        Código de color hexadecimal para las barras del gráfico. Por defecto es azul oscuro ('#1f4e78').

    Devuelve:
    --------
    pd.Series
        Serie de pandas ordenada de forma descendente con la importancia de cada variable.
    """
    # Calcular las importancias mediante la penalización del RMSE
    resultado_permutacion = permutation_importance(
        model,
        X_test,
        y_test,
        scoring='neg_root_mean_squared_error',
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1
    )
    
    # Convertir a una serie indexada por el nombre de las columnas
    importancias_medias = pd.Series(resultado_permutacion.importances_mean, index=X_test.columns)
    importancias_ordenadas = importancias_medias.sort_values(ascending=True)
    
    # Crear el gráfico de barras horizontales ordenado
    plt.figure(figsize=(10, 6))
    importancias_ordenadas.plot(
        kind='barh', 
        color=color_barras, 
        edgecolor='black', 
        alpha=0.85
    )
    
    plt.xlabel('Aumento en el RMSE (Pérdida de rendimiento al permutar)', fontsize=11)
    plt.title('Importancia de Variables por Permutación (Set de Prueba)', fontsize=13, fontweight='bold', pad=15)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()
    
    # Retorna las importancias de mayor a menor
    return importancias_ordenadas.sort_values(ascending=False)
