🌿 Diet Recommendation System using Machine Learning & Streamlit
🧠 Project Overview

This project is a Diet Recommendation System built using Python, Machine Learning, and Streamlit.
It analyzes user inputs such as Age, Gender, BMI, Health Condition, and Goal (Weight Loss / Weight Gain / Maintain Weight) to provide a personalized diet recommendation.

The system uses a trained model to suggest the best food choices for maintaining a healthy lifestyle.
It’s ideal for beginners learning how to integrate ML models with a web interface.

⚙️ Features

✅ Calculates BMI automatically from height and weight
✅ Predicts diet recommendation based on trained model
✅ User-friendly Streamlit web interface
✅ Handles unseen input labels safely (no errors)
✅ Suggests different diets for Weight Gain, Weight Loss, and Maintenance
✅ Uses data stored in a CSV file (customizable with 50+ food options)

🧩 Tech Stack

Python 3.13+

Pandas (for data handling)

Scikit-learn (for model training and encoding)

Joblib (for saving/loading models)

Streamlit (for web app UI)

📊 Dataset Columns
Age	Gender	BMI	HealthCondition	Goal	RecommendedFood
25	Male	22.4	None	Weight Loss	Grilled Chicken, Salad
35	Female	28.3	Diabetes	Weight Loss	Sprouts, Oats, Fruits
40	Male	18.9	None	Weight Gain	Milk, Rice, Eggs

📁 Dataset file: recommendation.csv

🚀 How to Run

Clone this repository

git clone https://github.com/<your-username>/diet-recommendation-system.git
cd diet-recommendation-system


Install dependencies

pip install streamlit pandas scikit-learn joblib


Run the Streamlit app

streamlit run app.py


Open in browser
You’ll see the web app at 👉 http://localhost:8501

🧠 How It Works

User enters personal details (age, gender, height, weight).

The system calculates BMI.

Inputs are encoded and passed into the trained model.

The model predicts the recommended food category.

The result is displayed beautifully on the Streamlit page with diet tips.

📦 Files in This Project
diet-recommendation-system/
│
├── app.py                # Streamlit frontend
├── dietcode.py           # Model training script
├── recommendation.csv    # Dataset file
├── diet_model.pkl        # Trained model
├── label_encoders.pkl    # Saved encoders
└── README.md             # Project description

💡 Future Improvements

Add user authentication for personalized history

Integrate calorie tracker APIs

Add nutrition chart visualization

Deploy app using Streamlit Cloud / Render

👩‍💻 Author

Aparna Lakshmi
🎓 B.Tech in Computer Science Engineering
💬 Passionate about Machine Learning & Real-world Projects
