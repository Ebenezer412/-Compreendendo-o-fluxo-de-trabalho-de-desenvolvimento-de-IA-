
# student_model.py
# Modelo fictício de evasão escolar

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Dados fictícios
data = pd.DataFrame({
    'grade': [80, 50, 90, 70, 60],
    'attendance': [95, 60, 90, 75, 50],
    'gender': ['M','F','F','M','M'],
    'socioeconomic_status': ['high','low','medium','low','medium'],
    'dropout_risk': [0,1,0,1,1]
})

data = pd.get_dummies(data, columns=['gender', 'socioeconomic_status'])
X = data.drop('dropout_risk', axis=1)
y = data['dropout_risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
model = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Acurácia:", accuracy_score(y_test, y_pred))
print("F1-Score:", f1_score(y_test, y_pred))
print("Matriz de Confusão:\n", confusion_matrix(y_test, y_pred))
