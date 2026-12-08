# Crédito Claro
Proyecto Integrador, Inteligencia Artificial 1. Sergio Salazar Soto, Universitaria de Colombia. Docente: Amaury Mendez.

## Problema e impacto
Muchas personas en Colombia solicitan crédito sin entender cómo se evalúa su riesgo ni qué derechos tienen ante las centrales de riesgo. El prototipo estima el riesgo y responde preguntas sobre esos derechos.

## Arquitectura
- Supervisado: regresión logística.
- Red neuronal: MLP (16, 8) con regularización L2.
- No supervisado: K-Means (3 grupos).
- RAG: recuperación TF-IDF sobre `normas.md` y generación con Gemini.
- Interfaz: Streamlit.

## Datos
German Credit (`credit-g`, OpenML), 1.000 registros. Depuración: selección de columnas, eliminación de nulos y duplicados.

## Ejecución
    pip install -r requirements.txt
    python preparar_datos.py
    streamlit run app.py
Clave en `.streamlit/secrets.toml`: `GEMINI_API_KEY = "..."`

## Sesgo y limitaciones
- Los datos son alemanes y antiguos: no representan a la población colombiana. No usar en decisiones reales.
- Sexo y edad se excluyen del modelo y se auditan en la app; pueden existir variables sustitutas.
- Hay pocos casos por grupo en la prueba, así que las diferencias son inciertas.
- TF-IDF no entiende sinónimos y el texto generado puede tener errores.

## Marco legal
Ley 1266 de 2008, Ley 2157 de 2021, Ley 1581 de 2012, Circular SIC 002 de 2024 y CONPES 4144. Sin ley integral de IA a finales de noviembre de 2026 (PL 025 de 2026 Cámara en trámite). Un uso real exigiría supervisión humana y explicación al afectado.
