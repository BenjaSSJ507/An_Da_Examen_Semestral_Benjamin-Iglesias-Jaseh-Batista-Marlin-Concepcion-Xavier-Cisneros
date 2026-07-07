import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt 
import numpy as np
import joblib

st.set_page_config(
    page_title="Predicción de Calidad del Vino",
    page_icon="🍷",
    layout="wide"
)

red = pd.read_csv("../winequality-red.csv", sep=";")
white = pd.read_csv("../winequality-white.csv", sep=";")

red["wine_type"] = "Tinto"
white["wine_type"] = "Blanco"

wine = pd.concat([red, white], ignore_index=True)

modelo = joblib.load("../models/modelo_vino.pkl")

menu = st.sidebar.radio(
    "Menú",
    [
        "Inicio",
        "Exploración",
        "Visualizaciones",
        "Predicción",
        "Modelos",
        "Acerca"
    ]
)
if menu == "Inicio":

    st.title("🍷 Sistema Inteligente de Predicción de Calidad del Vino")

    st.markdown("""
    ### Proyecto Final - Análisis de Datos

    Esta aplicación utiliza técnicas de **Machine Learning** para predecir la calidad de un vino a partir de sus características físico-químicas.

    En este proyecto se implementaron modelos de **Clasificación** y **Regresión**, seleccionando como mejor modelo un **Random Forest Regressor**.
    """)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Objetivo")
        st.write("""
        Desarrollar un modelo de Machine Learning capaz de estimar la calidad del vino
        utilizando variables químicas como acidez, alcohol, pH y sulfatos.
        """)

    with col2:
        st.subheader("👨‍💻 Integrantes")
        st.write("""
        - Benjamin Iglesias — Ingeniero de Machine Learning
        - Xavier Cisneros — Científico de Datos
        - Jaseh Batista — Analista de Datos
        - Marlin Concepción — Ingeniero de Datos
        """)

    st.divider()

    st.success("✅ Dashboard funcionando correctamente.")

if menu == "Inicio":
    st.title("Sistema Inteligente de Predicción de Calidad del Vino")

    ...

    st.success("✅ Dashboard funcionando correctamente.")

elif menu == "Exploración":

    st.title("Exploración del Dataset")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total de vinos", len(wine))

    with col2:
        st.metric("Variables", len(wine.columns))

    with col3:
        st.metric("Valores faltantes", wine.isnull().sum().sum())

    st.divider()

    st.subheader("Primeras filas del dataset")
    st.dataframe(wine.head())

    
    # Gráfica 1
    
    st.divider()

    st.subheader("Distribución de la Calidad del Vino")

    fig, ax = plt.subplots(figsize=(8,4))

    wine["quality"].value_counts().sort_index().plot(kind="bar", ax=ax)

    ax.set_xlabel("Calidad")
    ax.set_ylabel("Cantidad de vinos")
    ax.set_title("Distribución de la Calidad del Vino")

    plt.xticks(rotation=0)

    st.pyplot(fig)

    
    # Gráfica 2
    
    st.divider()

    st.subheader("Cantidad de Vinos por Tipo")

    fig, ax = plt.subplots(figsize=(6,4))

    conteo = wine["wine_type"].value_counts()

    ax.bar(conteo.index, conteo.values)

    ax.set_title("Cantidad de Vinos Tintos y Blancos")
    ax.set_xlabel("Tipo de vino")
    ax.set_ylabel("Cantidad")

    for i, v in enumerate(conteo.values):
        ax.text(i, v + 20, str(v), ha="center")

    st.pyplot(fig)

    
    # Gráfica 3
    
    st.divider()

    st.subheader("Relación entre Alcohol y Calidad")

    fig, ax = plt.subplots(figsize=(8,5))

    ax.scatter(
        wine["alcohol"],
        wine["quality"],
        alpha=0.5
    )

    ax.set_title("Alcohol vs Calidad del Vino")
    ax.set_xlabel("Alcohol (%)")
    ax.set_ylabel("Calidad")

    st.pyplot(fig)

    
    # Gráfica 4
    
    st.divider()

    st.subheader("Matriz de Correlación")

    fig, ax = plt.subplots(figsize=(10,8))

    corr = wine.select_dtypes(include=np.number).corr()

    cax = ax.imshow(corr, cmap="coolwarm")

    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)

    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)

    fig.colorbar(cax)

    st.pyplot(fig)

elif menu == "Visualizaciones":

    st.title("Visualizaciones Interactivas")

    st.write("Utiliza los controles para explorar el dataset.")

    # Control 1: Tipo de vino

    tipo = st.selectbox(
        "Selecciona el tipo de vino",
        ["Todos", "Tinto", "Blanco"]
    )

    if tipo == "Todos":
        datos = wine
    else:
        datos = wine[wine["wine_type"] == tipo]

    st.success(f"Mostrando datos para: {tipo}")

    # Control 2: Calidad

    rango = st.slider(
        "Selecciona el rango de calidad",
        min_value=int(wine["quality"].min()),
        max_value=int(wine["quality"].max()),
        value=(
            int(wine["quality"].min()),
            int(wine["quality"].max())
        )
    )

    # Filtrar datos
    datos = datos[
        (datos["quality"] >= rango[0]) &
        (datos["quality"] <= rango[1])
    ]

    st.write(f"Cantidad de vinos encontrados: {len(datos)}")

    
    # Gráfica
    

    st.divider()

    st.subheader("Distribución de la Calidad según los filtros")

    fig, ax = plt.subplots(figsize=(8,4))

    conteo = datos["quality"].value_counts().sort_index()

    ax.bar(conteo.index, conteo.values)

    ax.set_xlabel("Calidad")
    ax.set_ylabel("Cantidad")
    ax.set_title("Calidad de los vinos filtrados")

    st.pyplot(fig)

# PREDICCIÓN

elif menu == "Predicción":

    st.title("Predicción de Calidad del Vino")

    st.write(
        "Ingrese las características del vino para estimar su calidad mediante el modelo de Machine Learning."
    )

    st.subheader("Ingrese los datos del vino")

    fixed_acidity = st.number_input("Fixed Acidity", value=7.0)
    volatile_acidity = st.number_input("Volatile Acidity", value=0.50)
    citric_acid = st.number_input("Citric Acid", value=0.30)
    residual_sugar = st.number_input("Residual Sugar", value=2.0)
    chlorides = st.number_input("Chlorides", value=0.08)
    free_sulfur_dioxide = st.number_input("Free Sulfur Dioxide", value=15.0)
    total_sulfur_dioxide = st.number_input("Total Sulfur Dioxide", value=46.0)
    density = st.number_input("Density", value=0.996)
    pH = st.number_input("pH", value=3.30)
    sulphates = st.number_input("Sulphates", value=0.65)
    alcohol = st.number_input("Alcohol", value=10.5)

    wine_type = st.selectbox(
        "Tipo de vino",
        ["Tinto", "Blanco"]
    )

    if st.button("Predecir Calidad"):

        tipo_vino = 1 if wine_type == "Blanco" else 0

        datos = [[
            fixed_acidity,
            volatile_acidity,
            citric_acid,
            residual_sugar,
            chlorides,
            free_sulfur_dioxide,
            total_sulfur_dioxide,
            density,
            pH,
            sulphates,
            alcohol,
            tipo_vino
        ]]

        prediccion = modelo.predict(datos)

        calidad = prediccion[0]

        st.success(f"Calidad estimada: {calidad:.2f}")

        if calidad >= 7:
            st.info("Excelente calidad")

        elif calidad >= 6:
            st.info("Buena calidad")

        elif calidad >= 5:
            st.warning("Calidad aceptable")

        else:
            st.error("Calidad baja")


# COMPARACIÓN DE MODELOS

elif menu == "Modelos":

    st.title("Comparación de Modelos")

    st.write(
        "En esta sección se muestran los resultados obtenidos durante el entrenamiento de los modelos de Machine Learning."
    )

    st.subheader("Resultados obtenidos")

    resultados = pd.DataFrame({

        "Modelo": [
            "Random Forest Classifier",
            "Support Vector Machine (SVM)",
            "Random Forest Regressor",
            "Support Vector Regressor (SVR)"
        ],

        "Métrica": [
            "Accuracy",
            "Accuracy",
            "R²",
            "R²"
        ],

        "Resultado": [
            0.71,
            0.47,
            0.50,
            0.14
        ]

    })

    st.dataframe(resultados, use_container_width=True)

    st.divider()

    st.success(
        "El modelo seleccionado fue Random Forest Regressor."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("R²", "0.50")

    with col2:
        st.metric("MAE", "0.44")

    with col3:
        st.metric("RMSE", "0.61")

    st.info("""
    El modelo **Random Forest Regressor** obtuvo el mejor desempeño durante el entrenamiento,
    por lo que fue seleccionado para realizar las predicciones del dashboard.
    """)


elif menu == "Acerca":

    st.title("Acerca del Proyecto")

    st.write("""
    ## Sistema Inteligente de Predicción de Calidad del Vino

    Este dashboard fue desarrollado como proyecto final del curso de Análisis de Datos.

    ### Herramientas utilizadas

    - Python
    - Pandas
    - NumPy
    - Matplotlib
    - Scikit-Learn
    - Streamlit

    ### Integrantes

    - Benjamin Iglesias
    - Marlin Concepción
    - Jaeh Batista
    - Xavier Cisneros
    """)

    st.divider()
    st.subheader("Conclusión")
    st.write("""
             El desarrollo de este proyecto permitió integrar los conocimientos adquiridos
             durante el curso de Análisis de Datos, aplicando técnicas de preprocesamiento,
             análisis exploratorio, entrenamiento y evaluación de modelos de Machine Learning.
             Se desarrolló un dashboard interactivo que facilita la visualización del conjunto de datos y la predicción de la calidad del vino de manera sencilla e intuitiva.
             Tras evaluar diferentes algoritmos, el modelo **Random Forest Regressor** fue el
             que obtuo el mejor desempeño, por lo que fue seleccionado para realizar las
             predicciones del sistema. Este proyecto demuestra cómo la ciencia de datos y el
             aprendizaje automático pueden apoyar la toma de decisiones mediante herramientas
             interactivas, permitiendo transformar datos en información útil para el usuario final.
             """)