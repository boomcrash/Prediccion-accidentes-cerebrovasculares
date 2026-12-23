# Predicción de riesgo de accidente cerebrovascular

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)

Modelo de aprendizaje automático que estima si un paciente tiene probabilidad de sufrir un accidente cerebrovascular a partir de datos clínicos y de estilo de vida.

> Proyecto educativo. No sustituye una evaluación médica.

## Cómo funciona

1. **Datos:** `dataset/strokeData.csv` con edad, género, hipertensión, enfermedad cardíaca, estado civil, tipo de trabajo, zona de residencia, nivel promedio de glucosa, IMC y hábito de fumar. La variable objetivo es `stroke`.
2. **Preparación:** codificación one-hot de las variables categóricas, relleno de valores faltantes y división 70 % entrenamiento y 30 % prueba.
3. **Modelo:** `RandomForestClassifier` de scikit-learn.
4. **Resultado:** `predictor.py` imprime la precisión sobre el conjunto de prueba y guarda el modelo en `model.pkl`.

## Limitaciones

El dataset está muy desbalanceado: hay pocos casos positivos. Por eso la precisión global puede parecer alta aunque el modelo detecte pocos casos reales.

## Siguientes mejoras

- Evaluar con sensibilidad, precisión, F1 y curva ROC en lugar de solo exactitud.
- Tratar el desbalanceo (SMOTE o pesos de clase) y validar con validación cruzada.
- Ajustar hiperparámetros y comparar con otros modelos.
- Exponer el modelo como API.

## Ejecutar

```bash
pip install pandas numpy scikit-learn
python predictor.py
```
