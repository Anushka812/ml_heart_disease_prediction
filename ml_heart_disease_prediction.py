import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn import preprocessing

#step 2: data preparation

disease_df = pd.read_csv("../../Downloads/framingham.csv")
disease_df.drop(columns=['education'], inplace=True, axis=1)
disease_df.rename(columns={'male':'Sex_male'}, inplace=True)

disease_df.dropna(axis=0, inplace=True)
disease_df.head()

print(disease_df.TenYearCHD.value_counts())

#step 3: splitting the data into test and train sets
X = np.asarray(disease_df[['age', 'Sex_male', 'cigsPerDay','totChol', 'sysBP', 'glucose']])
y = np.asarray(disease_df['TenYearCHD'])
X = preprocessing.StandardScaler().fit(X).transform(X)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=4)
print('Train set:', X_train.shape, y_train.shape)
print('Test set:', X_test.shape, y_test.shape)

#step 4: exploratory data analysis of heart disease dataset
# 10 year's CHD record of patients
plt.figure(figsize=(7,5))
sns.countplot(x='TenYearCHD', data=disease_df, palette="BuGn_r")
plt.show()

#counting number of patients with CHD
laste = disease_df['TenYearCHD'].plot()
plt.show(laste)

#step 5: fitting logistic regression model for heart disease prediction
from sklearn.linear_model import LogisticRegression
logreg = LogisticRegression()
logreg.fit(X_train, y_train)
y_pred = logreg.predict(X_test)

#step 6: evaluating logistic regression model
from sklearn.metrics import accuracy_score
print("Accuracy of logistic regression model is: ", accuracy_score(y_test, y_pred))

#confusion matrix plot
from sklearn.metrics import confusion_matrix, classification_report
print("Details of confusion matrix=")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
conf_matrix = pd.DataFrame(data=cm, columns=['Predicted No CHD', 'Predicted CHD'], index=['Actual No CHD', 'Actual CHD'])
plt.figure(figsize=(8,5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Greens')

plt.show()