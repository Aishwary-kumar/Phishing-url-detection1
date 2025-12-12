import numpy as np
import pandas as pd
from sklearn import metrics
import warnings
import pickle
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')

# Load data
data = pd.read_csv("phishing.csv")
data = data.drop(['Index'], axis=1)

# Split data
X = data.drop(["class"], axis=1)
y = data["class"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model (best from notebook)
gbc = GradientBoostingClassifier(max_depth=4, learning_rate=0.7)
gbc.fit(X_train, y_train)

# Test accuracy
y_test_gbc = gbc.predict(X_test)
acc_test_gbc = metrics.accuracy_score(y_test, y_test_gbc)
print(f"Accuracy on test data: {acc_test_gbc:.3f}")

# Save the model
pickle.dump(gbc, open('pickle/model.pkl', 'wb'))
print("Model retrained and saved.")
