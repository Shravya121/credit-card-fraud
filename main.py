import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from imblearn.under_sampling import RandomUnderSampler
import sys

# Step 1: Load the Dataset
df = pd.read_csv(r"C:\Users\shrav\PycharmProjects\pythonProject4\creditcard.csv")

# Step 2: Check for missing values
missing_values = df.isnull().sum()
print("Missing values in each column:\n", missing_values[missing_values > 0])

# Step 3: Handle Missing Values
# Only impute numeric columns
print("Step 1 completed: Checking data types")
numeric_cols = df.select_dtypes(include=[np.number]).columns
non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns
print("Numeric columns:", list(numeric_cols))
print("Non-numeric columns:", list(non_numeric_cols))

# Impute missing numeric values using mean
imputer = SimpleImputer(strategy='mean')
df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
print("Step 2 completed: Numeric missing values imputed")

# Step 4: Feature Scaling for 'Amount' and 'Time'
scaler = StandardScaler()
df['scaled_Amount'] = scaler.fit_transform(df[['Amount']])
df['scaled_Time'] = scaler.fit_transform(df[['Time']])
df = df.drop(['Amount', 'Time'], axis=1)
print("Step 3 completed: Scaling done for Amount and Time")

# Step 5: Handle Class Imbalance
X = df.drop('Class', axis=1)
y = df['Class']

rus = RandomUnderSampler(random_state=42)
X_resampled, y_resampled = rus.fit_resample(X, y)
print("Step 4 completed: Class imbalance handled")

# Visualize the class distribution after resampling
sns.countplot(x=y_resampled)
plt.title("Class Distribution After Resampling")
plt.show(block=False)
plt.pause(2)
plt.close()

# Step 6: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.3, random_state=42)
print("Step 5 completed: Train-test split done")

# Step 7: Model Training
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Step 6 completed: Model trained")

# Step 8: Predictions
y_pred = model.predict(X_test)
print("Step 7 completed: Predictions made")

# Step 9: Model Evaluation
try:
    conf_matrix = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", conf_matrix)
    print("Classification Report:\n", classification_report(y_test, y_pred))
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy:", accuracy)
    sys.stdout.flush()
except Exception as e:
    print("Error while evaluating model:", e)

# Step 10: Visualize Confusion Matrix
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=['Non-Fraud', 'Fraud'], yticklabels=['Non-Fraud', 'Fraud'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.show()
import joblib

# Save the trained model and preprocessors
joblib.dump(model, 'model.pkl')        # Save RandomForest model
joblib.dump(scaler, 'scaler.pkl')      # Save StandardScaler used for 'Amount' and 'Time'
joblib.dump(imputer, 'imputer.pkl')    # Save SimpleImputer if used

