import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib

df = pd.read_csv(r"D:\smart app project Dr.Heba\smart\dataset.csv")
df_severity = pd.read_csv(r"D:\smart app project Dr.Heba\smart\Symptom-severity.csv")
df_desc = pd.read_csv(r"D:\smart app project Dr.Heba\smart\symptom_Description.csv")
df_prec = pd.read_csv(r"D:\smart app project Dr.Heba\smart\symptom_precaution.csv")

print("Shape of data:", df.shape)
print(df.head())
print(df.info())
print(df.isnull().sum())


cols_to_drop = [f"Symptom_{i}" for i in range(10, 18)]
df = df.drop(columns=cols_to_drop)

print("New Shape", df.shape)
df.head()

df.columns = df.columns.str.strip()
df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
df_desc.columns = df_desc.columns.str.strip()
df_prec.columns = df_prec.columns.str.strip()


# Disease distribution
plt.figure(figsize=(12,6))
sns.countplot(data=df, x="Disease", order=df['Disease'].value_counts().index)
plt.xticks(rotation=90)
plt.title("Disease Distribution")
plt.tight_layout()
plt.show()

# Top symptoms
symptoms = df.drop("Disease", axis=1).values.ravel()
symptoms = pd.Series(symptoms).dropna()

plt.figure(figsize=(12,6))
symptoms.value_counts().head(20).plot(kind='bar')
plt.title("Top 20 Common Symptoms")
plt.xlabel("Symptom")
plt.ylabel("Count")
plt.tight_layout()
plt.show()



severity_map = dict(zip(df_severity["Symptom"], df_severity["weight"]))


df_filled = df.copy()
symptom_cols = df_filled.columns[1:]

for col in symptom_cols:
    df_filled[col] = df_filled[col].map(severity_map).fillna(0)

le = LabelEncoder()
df_filled["Disease"] = le.fit_transform(df_filled["Disease"])


X = df_filled.drop("Disease", axis=1)
y = df_filled["Disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

dt = DecisionTreeClassifier(criterion="entropy", max_depth=10)
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)
print("Decision Tree Accuracy:", accuracy_score(y_test, dt_pred))



# Decision Tree Confusion Matrix
dt_cm = confusion_matrix(y_test, dt_pred)

plt.figure(figsize=(10, 7))
sns.heatmap(dt_cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

import os
BASE_DIR = r"D:\smart app project Dr.Heba"
MODEL_DIR = os.path.join(BASE_DIR, "ml")

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(dt, os.path.join(MODEL_DIR, "model.pkl"))
joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
joblib.dump(severity_map, os.path.join(MODEL_DIR, "severity_map.pkl"))
joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, "symptom_columns.pkl"))

print("✅ Model saved successfully")