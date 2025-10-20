
# hospital_model.py
# Modelo fictício de readmissão hospitalar

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score, confusion_matrix

# Dados fictícios
data = pd.DataFrame({
    'age': [70, 50, 60, 80, 55],
    'num_previous_admissions': [2,0,1,3,1],
    'comorbidity': [1,0,1,1,0],
    'readmission_risk': [1,0,0,1,0]
})

X = data.drop('readmission_risk', axis=1)
y = data['readmission_risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
model = GradientBoostingClassifier(n_estimators=10, max_depth=3, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("Matriz de Confusão:\n", confusion_matrix(y_test, y_pred))
