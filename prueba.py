import pandas as pd

products = pd.read_csv("product_info.csv")
reviews = pd.read_csv("reviews.csv")

merged = reviews.merge(products, on="product_id", how="left")

merged.head()