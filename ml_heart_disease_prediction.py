import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn import preprocessing

#step 2: data preparation

disease_df = pd.read_csv("framingham.csv")
disease_df.drop(columns=['education'], inplace=True, axis=1)
disease_df.rename(columns={'male':'Sex_male'}, inplace=True)

disease_df.dropna(axis=0, inplace=True)
disease_df.head()

print(disease_df.TenYearCHD.value_counts())
