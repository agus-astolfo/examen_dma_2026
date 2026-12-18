# Maestría en Ciencia de Datos, COHORTE 2026-2027 
## Trabajo final: Examen de Data Mining Avanzado 2026
Integrantes del grupo:
- Agustina Astolfo 
- Delfina Chávez Ortega
- Leonardo Perez 
- Carlos Pena 
- Diego Pokorski 


## Propósito
Implementar un flujo de trabajo modular, reproducible y libre de *data leakage* para resolver problemas de clasificación y regresión sobre datos tabulares heterogéneos (variables numéricas, categóricas y valores faltantes).

Conjunto de datos
- Clasificación – Adult Income (UCI): predecir si el ingreso anual de una persona supera los USD 50.000. 
- Regresión – Ames House Prices: predecir el precio de venta de viviendas. 
Etapas que contiene este pipeline: 
I. Análisis exploratorio de datos:
II. Preprocesamiento:
III. Comparación de modelos:
IV. Optimización de hiperparámetros:
V. Validación:
VI. Interpretación:
VII. Reporte final:

## Estructura del Proyecto
- `data`: Almacenamiento de los conjuntos de datos originales sin alterar.
- - `notebooks/`: Contiene los 10 ejercicios del trabajo final.
- `src/toolkit.py`: Funciones de preprocesamiento (`ColumnTransformer`), (`crear_pipeline_estimador`), validación cruzada (`evaluate_model`) e interpretabilidad (`explain_model`).
- `reports`: Figuras y tablas exportadas automáticamente. ######ESTO FALTA AGREGAR#####
-  `requirements`: Librerías utilizadas y sus versiones

## Cómo ejecutar sobre un dataset nuevo
1. Instalar dependencias: `pip install -r requirements.txt`
