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