# -------------------------------------------
# 🍎 Diet Recommendation System using ML
# -------------------------------------------

# Step 1: Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib

# Step 2: Load dataset
data = pd.read_csv("recommadation.csv", sep=';')
data.columns = data.columns.str.strip()  # remove spaces

print("✅ Columns found in file:")
print(list(data.columns))

print("===== Sample of Dataset =====")
print(data.head(), "\n")

# Step 3: Encode categorical columns
label_encoders = {}
for col in ["Gender", "HealthCondition", "Goal", "RecommendedFood"]:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le  # store encoder for later use

# Step 4: Split features (X) and target (y)
X = data[["Age", "Gender", "BMI", "HealthCondition", "Goal"]]
y = data["RecommendedFood"]

# Step 5: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Train the Decision Tree model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Step 7: Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model trained successfully with accuracy: {accuracy*100:.2f}%\n")

# Step 8: Save the trained model and encoders
joblib.dump(model, "diet_recommendation_model.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")
print("💾 Model and encoders saved successfully!\n")

# Step 9: Load model again (for testing or later use)
model = joblib.load("diet_recommendation_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")
print("✅ Model and encoders loaded successfully!\n")

# Step 10: Take user input
print("===== Enter Your Details =====")
age = int(input("Enter your age: "))
gender = input("Enter gender (Male/Female): ")
bmi = float(input("Enter your BMI: "))
health = input("Enter health condition (e.g., None, BP, Diabetes): ")
goal = input("Enter your goal (Weight Loss / Weight Gain / Healthy Maintenance): ")

# Step 11: Encode user input safely
def safe_encode(value, encoder):
    try:
        return encoder.transform([value])[0]
    except:
        print(f"⚠️ Warning: '{value}' not found in training data. Using default value.")
        return 0

gender_val = safe_encode(gender, label_encoders["Gender"])
health_val = safe_encode(health, label_encoders["HealthCondition"])
goal_val = safe_encode(goal, label_encoders["Goal"])

# Step 12: Make prediction
prediction = model.predict([[age, gender_val, bmi, health_val, goal_val]])
recommended_food = label_encoders["RecommendedFood"].inverse_transform(prediction)

print("\n===== 🥗 Recommended Diet =====")
print("Recommended Food:", recommended_food[0])
print("\n🎉 Prediction complete! Enjoy your healthy diet!")
