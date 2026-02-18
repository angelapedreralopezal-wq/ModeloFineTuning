# ==============================
# IMPORTAR LIBRERÍAS
# ==============================
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
import evaluate

# ==============================
# 1️⃣ CARGAR DATASETS Y UNIRLOS
# ==============================
products = pd.read_csv("product_info.csv")
reviews = pd.read_csv("reviews.csv")

# LEFT JOIN para mantener todas las reviews
merged = reviews.merge(products, on="product_id", how="left")

print("Primeras filas del merge:")
print(merged.head())
print("\nInformación del merge:")
print(merged.info())

# ==============================
# 2️⃣ SELECCIONAR COLUMNAS ÚTILES Y LIMPIAR
# ==============================
df = merged[["review_text", "is_recommended"]].dropna()
df["label"] = df["is_recommended"].astype(int)
df = df[["review_text", "label"]]

print(f"\nShape del dataset limpio: {df.shape}")
print(df.head())

# ==============================
# 3️⃣ CONVERTIR A DATASET DE HUGGING FACE
# ==============================
dataset = Dataset.from_pandas(df)
dataset = dataset.train_test_split(test_size=0.2, seed=42)

train_dataset = dataset["train"]
test_dataset = dataset["test"]

# ==============================
# 4️⃣ TOKENIZACIÓN
# ==============================
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_function(examples):
    return tokenizer(examples["review_text"], padding="max_length", truncation=True)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# ==============================
# 5️⃣ CARGAR MODELO PREENTRENADO
# ==============================
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# ==============================
# 6️⃣ MÉTRICAS
# ==============================
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

# ==============================
# 7️⃣ ARGUMENTOS DE ENTRENAMIENTO
# ==============================
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
)

# ==============================
# 8️⃣ ENTRENADOR Y FINE-TUNING
# ==============================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics,
)

print("Iniciando el entrenamiento...")
trainer.train()
