import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["duration", "credit_amount", "installment_commitment"]
CAT = ["checking_status", "credit_history", "purpose", "savings_status", "employment"]
NOMBRES = {"duration": "Plazo (meses)", "credit_amount": "Monto (marcos alemanes)",
           "installment_commitment": "Cuota sobre ingreso (nivel 1 a 4)",
           "checking_status": "Cuenta corriente", "credit_history": "Historial",
           "purpose": "Destino", "savings_status": "Ahorros", "employment": "Antigüedad laboral"}

st.set_page_config(page_title="Crédito Claro", page_icon="💳", layout="wide")

@st.cache_resource
def entrenar():
    df = pd.read_csv("datos_limpios.csv")
    X, y = df[NUM + CAT], (df["class"] == "bad").astype(int)  # 1 = riesgo
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    def pipe(modelo):
        pre = ColumnTransformer([("n", StandardScaler(), NUM),
                                 ("c", OneHotEncoder(handle_unknown="ignore"), CAT)],
                                sparse_threshold=0)
        return make_pipeline(pre, modelo).fit(Xtr, ytr)
    modelos = {
        "Regresión logística": pipe(LogisticRegression(max_iter=1000)),
        "Red neuronal MLP": pipe(MLPClassifier((16, 8), alpha=1.0, max_iter=2000, random_state=42)),
    }
    escala = StandardScaler().fit(Xtr[NUM])
    km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(escala.transform(Xtr[NUM]))
    return df, modelos, Xte, yte, escala, km

@st.cache_resource
def indexar():
    texto = open("normas.md", encoding="utf-8").read()
    partes = ["## " + p.strip() for p in texto.split("\n## ")[1:]]
    vec = TfidfVectorizer(strip_accents="unicode")
    return partes, vec, vec.fit_transform(partes)

def recuperar(pregunta, k=3):
    partes, vec, matriz = indexar()
    sim = cosine_similarity(vec.transform([pregunta]), matriz)[0]
    return [partes[i] for i in sim.argsort()[::-1][:k] if sim[i] > 0.05]

def generar(pregunta, contexto):
    from google import genai
    cliente = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    prompt = ("Responde en español, de forma breve y SOLO con el contexto. "
              "Si no está allí, dilo.\n\nCONTEXTO:\n" + "\n\n".join(contexto) +
              "\n\nPREGUNTA: " + pregunta)
    modelo = st.secrets.get("GEMINI_MODEL", "gemini-flash-latest")
    return cliente.models.generate_content(model=modelo, contents=prompt).text

df, modelos, Xte, yte, escala, km = entrenar()
st.title("Crédito Claro")
st.write("Estima el riesgo de un crédito y explica tus derechos en Colombia. "
         "Prototipo académico: no aprueba ni niega créditos.")
t1, t2, t3 = st.tabs(["Evaluar riesgo", "Preguntar por mis derechos", "Métricas y sesgo"])

with t1:
    nombre = st.radio("Modelo", list(modelos), horizontal=True)
    cols, datos = st.columns(2), {}
    for i, c in enumerate(NUM + CAT):
        with cols[i % 2]:
            if c in NUM:
                datos[c] = st.number_input(NOMBRES[c], int(df[c].min()), int(df[c].max()), int(df[c].median()))
            else:
                datos[c] = st.selectbox(NOMBRES[c], sorted(df[c].unique()))
    if st.button("Calcular riesgo", type="primary"):
        x = pd.DataFrame([datos])
        p = modelos[nombre].predict_proba(x)[0, 1]
        st.metric("Probabilidad estimada de incumplimiento", f"{p:.0%}")
        st.progress(float(p))
        grupo = km.predict(escala.transform(x[NUM]))[0]
        st.write(f"Perfil similar (K-Means): grupo {grupo + 1}. Promedios del grupo:")
        centro = escala.inverse_transform(km.cluster_centers_)[grupo]
        st.dataframe(pd.DataFrame([centro], columns=[NOMBRES[c] for c in NUM]).round(1), hide_index=True)

with t2:
    q = st.text_input("Tu pregunta", "¿Cuánto tiempo dura un reporte negativo?")
    if st.button("Preguntar"):
        ctx = recuperar(q)
        if not ctx:
            st.info("No encontré eso en los documentos. Prueba con otras palabras.")
        else:
            try:
                st.write(generar(q, ctx))
            except Exception as e:
                st.warning(f"No se pudo generar la respuesta ({type(e).__name__}). "
                           "Revisa GEMINI_API_KEY. Abajo están los fragmentos recuperados.")
            with st.expander("Fuentes recuperadas", expanded=True):
                st.markdown("\n\n".join(ctx))

with t3:
    filas = []
    for n, m in modelos.items():
        p = m.predict_proba(Xte)[:, 1]
        filas.append({"Modelo": n, "Exactitud": accuracy_score(yte, p > .5),
                      "F1 (riesgo)": f1_score(yte, p > .5), "ROC AUC": roc_auc_score(yte, p)})
    st.dataframe(pd.DataFrame(filas).round(3), hide_index=True)
    st.subheader("Auditoría por grupo")
    nombre_a = st.selectbox("Modelo a auditar", list(modelos))
    meta = df.loc[Xte.index]
    pred = pd.Series(modelos[nombre_a].predict(Xte), index=Xte.index)
    grupos = {"Sexo": meta.personal_status.str.startswith("female").map({True: "Mujer", False: "Hombre"}),
              "Edad": (meta.age < 26).map({True: "Menor de 26", False: "26 o más"})}
    for titulo, g in grupos.items():
        tabla = [{titulo: v, "Casos": int((g == v).sum()),
                  "Marcados como riesgo": pred[g == v].mean(),
                  "Falsos positivos": pred[(g == v) & (yte == 0)].mean()} for v in g.unique()]
        st.dataframe(pd.DataFrame(tabla).round(3), hide_index=True)
    st.caption("Sexo y edad no entran al modelo; solo se usan para auditarlo. "
               "Otras variables pueden actuar como sustitutas.")
