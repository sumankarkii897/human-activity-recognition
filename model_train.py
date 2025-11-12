import pandas as pd
from sklearn.model_selection import train_test_split
""" we use random forest """
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import joblib
# Load dataset
data=pd.read_csv("HAR.csv")
# Preprocess the dataset
X=data.drop("Activity",axis=1)
y=data["Activity"]
# Save feature names for Streamlit input
feature_names = list(X.columns)
joblib.dump(feature_names, "HAR_features.pkl")
""" Split into Train and test sets
"""
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
""" Feature Scaling """
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
""" Train the Random Forest Classifier"""
model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(X_train,y_train)
""" prediction on test set"""
y_pred=model.predict(X_test)
""" Evaluating the model using accuracy,precision,recall ,f1score """
accuracy=accuracy_score(y_test,y_pred)
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')
print(f"Accuracy : {accuracy *100:.2f}")
print(f"Recall : {recall*100:.2f}")
print(f"precision : {precision*100:.2f}")
print(f"f1 Score: {f1*100:.2f}")
""" Visualizing the Confusion Matrix using heatmap """
cm=confusion_matrix(y_test,y_pred)
sns.heatmap(cm,annot=True,fmt='d', cmap='Blues')
plt.title("Confusion matrix")
plt.show()
joblib.dump(scaler,"HAR_scaler.pkl")
joblib.dump(model,"HAR_model.pkl")
print("Model saved Successfully.")