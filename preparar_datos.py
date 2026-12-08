"""Descarga German Credit (OpenML), lo depura y guarda datos_limpios.csv."""
from sklearn.datasets import fetch_openml

COLUMNAS = ["checking_status", "duration", "credit_history", "purpose",
            "credit_amount", "savings_status", "employment",
            "installment_commitment", "personal_status", "age", "class"]

df = fetch_openml("credit-g", version=1, as_frame=True).frame[COLUMNAS]
df = df.dropna().drop_duplicates()
df.to_csv("datos_limpios.csv", index=False)
print(df.shape)
