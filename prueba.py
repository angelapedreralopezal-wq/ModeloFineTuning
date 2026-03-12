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

# Cargar el dataset
reviews = pd.read_csv("reviews.csv")

print("Primeras filas del dataset de reviews:")
print(reviews.head())
print("\nInformación del dataset:")
print(reviews.info())

# Seleccionamos solo las columnas relevantes y limpiamos los datos
df = reviews[["review_text", "is_recommended"]].dropna()
df["label"] = df["is_recommended"].astype(int)
df = df[["review_text", "label"]]

df = df.sample(n=1000, random_state=42) # Usamos una muestra de 1000 reviews para acelerar el proceso de entrenamiento

print(f"\nShape del dataset limpio: {df.shape}")
print(df.head())

# Convertir a Hugging Face Dataset
dataset = Dataset.from_pandas(df)
dataset = dataset.train_test_split(test_size=0.2, seed=42)

train_dataset = dataset["train"]
test_dataset = dataset["test"]

# Tokenización
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_function(examples):
    return tokenizer(examples["review_text"], padding="max_length", truncation=True)

tokenized_train = train_dataset.map(tokenize_function, batched=True)
tokenized_test = test_dataset.map(tokenize_function, batched=True)

# Cargar modelo pre-entrenado
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# Métrica de evaluación
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

# Configuración del entrenamiento
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
)

# Entrenar modelo
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    compute_metrics=compute_metrics,
)

print("Iniciando el entrenamiento...")
trainer.train()
