import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("student_performance.csv")

# ==========================
# Dataset Information
# ==========================

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

# ==========================
# Label Encoding
# ==========================

le = LabelEncoder()

categorical_columns = df.select_dtypes(include=["object", "string"]).columns

for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

print("\nAfter Label Encoding")
print(df.head())

# ==========================
# Features and Target
# ==========================

X = df.drop("G3", axis=1)
y = df["G3"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================
# Train Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
# ==========================
# Linear Regression
# ==========================

from sklearn.linear_model import LinearRegression

lr = LinearRegression()

# Train Model
lr.fit(X_train, y_train)

# Prediction
lr_pred = lr.predict(X_test)

print("\n✅ Linear Regression Model Trained Successfully")

print("\nFirst 10 Predictions")
print(lr_pred[:10])
# ==========================
# Linear Regression Evaluation
# ==========================

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, lr_pred)
mse = mean_squared_error(y_test, lr_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, lr_pred)

print("\n========== Linear Regression Performance ==========")

print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
# ==========================
# Decision Tree Regressor
# ==========================

from sklearn.tree import DecisionTreeRegressor

dt = DecisionTreeRegressor(random_state=42)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

print("\n✅ Decision Tree Model Trained Successfully")

print("\nFirst 10 Predictions")
print(dt_pred[:10])

print("\n========== Decision Tree Performance ==========")

print("MAE :", mean_absolute_error(y_test, dt_pred))
print("MSE :", mean_squared_error(y_test, dt_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, dt_pred)))
print("R2 Score:", r2_score(y_test, dt_pred))
# ==========================
# Random Forest Regressor
# ==========================

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train Model
rf.fit(X_train, y_train)

# Prediction
rf_pred = rf.predict(X_test)

print("\n✅ Random Forest Model Trained Successfully")

print("\nFirst 10 Predictions")
print(rf_pred[:10])

print("\n========== Random Forest Performance ==========")

print("MAE :", mean_absolute_error(y_test, rf_pred))
print("MSE :", mean_squared_error(y_test, rf_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
print("R2 Score:", r2_score(y_test, rf_pred))
# ==========================
# Model Comparison
# ==========================

print("\n==============================")
print("MODEL COMPARISON")
print("==============================")

print("Linear Regression R2 :", r2)
print("Decision Tree R2     :", r2_score(y_test, dt_pred))
print("Random Forest R2     :", r2_score(y_test, rf_pred))

if r2 > r2_score(y_test, dt_pred) and r2 > r2_score(y_test, rf_pred):
    print("\n🏆 Best Model : Linear Regression")
elif r2_score(y_test, dt_pred) > r2_score(y_test, rf_pred):
    print("\n🏆 Best Model : Decision Tree")
else:
    print("\n🏆 Best Model : Random Forest")
    # ==========================
# Student Performance Prediction System
# ==========================

print("\n========== STUDENT PERFORMANCE PREDICTION ==========")

school = int(input("School (0=GP, 1=MS): "))
sex = int(input("Sex (0=F, 1=M): "))
age = int(input("Age: "))
address = int(input("Address (0=R, 1=U): "))
famsize = int(input("Family Size (0=GT3, 1=LE3): "))
Pstatus = int(input("Parent Status (0=A, 1=T): "))
Medu = int(input("Mother Education (0-4): "))
Fedu = int(input("Father Education (0-4): "))
Mjob = int(input("Mother Job (encoded value): "))
Fjob = int(input("Father Job (encoded value): "))
reason = int(input("Reason (encoded value): "))
guardian = int(input("Guardian (encoded value): "))
traveltime = int(input("Travel Time (1-4): "))
studytime = int(input("Study Time (1-4): "))
failures = int(input("Past Failures: "))
schoolsup = int(input("School Support (0/1): "))
famsup = int(input("Family Support (0/1): "))
paid = int(input("Paid Classes (0/1): "))
activities = int(input("Activities (0/1): "))
nursery = int(input("Nursery (0/1): "))
higher = int(input("Higher Education (0/1): "))
internet = int(input("Internet (0/1): "))
romantic = int(input("Romantic (0/1): "))
famrel = int(input("Family Relationship (1-5): "))
freetime = int(input("Free Time (1-5): "))
goout = int(input("Go Out (1-5): "))
Dalc = int(input("Workday Alcohol (1-5): "))
Walc = int(input("Weekend Alcohol (1-5): "))
health = int(input("Health (1-5): "))
absences = int(input("Absences: "))
G1 = int(input("G1 Grade: "))
G2 = int(input("G2 Grade: "))

prediction = lr.predict([[
    school, sex, age, address, famsize, Pstatus,
    Medu, Fedu, Mjob, Fjob, reason, guardian,
    traveltime, studytime, failures,
    schoolsup, famsup, paid, activities,
    nursery, higher, internet, romantic,
    famrel, freetime, goout,
    Dalc, Walc, health, absences,
    G1, G2
]])

print("\n🎓 Predicted Final Grade (G3):", round(prediction[0], 2))
import matplotlib.pyplot as plt
plt.figure(figsize=(8,5))
plt.hist(df["G3"], bins=20)
plt.title("Distribution of Final Grade (G3)")
plt.xlabel("Final Grade")
plt.ylabel("Number of Students")
plt.show()
plt.figure(figsize=(8,5))
plt.scatter(y_test, lr_pred)
plt.xlabel("Actual Grade")
plt.ylabel("Predicted Grade")
plt.title("Actual vs Predicted Grades")
plt.show()
plt.figure(figsize=(8,5))
plt.scatter(df["studytime"], df["G3"])
plt.xlabel("Study Time")
plt.ylabel("Final Grade")
plt.title("Study Time vs Final Grade")
plt.show()
plt.figure(figsize=(8,5))
plt.scatter(df["absences"], df["G3"])
plt.xlabel("Absences")
plt.ylabel("Final Grade")
plt.title("Absences vs Final Grade")
plt.show()
plt.figure(figsize=(8,5))
plt.scatter(df["Medu"], df["G3"])
plt.xlabel("Mother Education")
plt.ylabel("Final Grade")
plt.title("Mother Education vs Final Grade")
plt.show()