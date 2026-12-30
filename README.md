# 🏥 Advanced Healthcare AI Platform

An AI-powered healthcare analytics and health risk prediction platform developed using Python, Machine Learning, Flask, HTML, and CSS.

## 📌 Project Overview

The Advanced Healthcare AI Platform analyzes healthcare-related data and predicts potential health risk levels using Machine Learning algorithms.

Users can enter basic health information through a web interface and receive a predicted health risk result.

**Note:** This project uses a synthetic dataset for educational purposes. It is not a clinically validated medical tool and must not be used for diagnosis or treatment decisions.

## 🚀 Features

- Health information input form.
- BMI calculation.
- Healthcare dataset generation.
- Data analysis and visualization.
- Machine Learning model training.
- Health risk prediction.
- Flask-based web application.
- User-friendly HTML and CSS interface.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Flask
- HTML5
- CSS3
- Joblib
- Git and GitHub

## 📸 Project Screenshots

### 1. Healthcare Application Homepage

![Healthcare Homepage](screenshort/homepage.png)

### 2. Healthcare Prediction Result

![Healthcare Prediction Result](screenshort/result.png)

## 📂 Project Structure

```text
Advanced-Healthcare-AI-Platform/
│
├── dataset/
│   └── healthcare_records_100k.csv
│
├── machine_learning/
│   ├── train_model.py
│   └── test_model.py
│
├── models/
│   └── health_risk_model.pkl
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── screenshort/
│   ├── homepage.png
│   └── result.png
│
├── app.py
├── data_analysis.py
├── generate_dataset.py
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/uppilidileep-code/Advanced-Healthcare-AI-Platform.git
```

### Step 2: Open Project Folder

```bash
cd Advanced-Healthcare-AI-Platform
```

### Step 3: Create Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Required Libraries

```bash
pip install flask pandas numpy matplotlib seaborn scikit-learn joblib
```

### Step 6: Run the Application

```bash
python app.py
```

### Step 7: Open in Browser

```text
http://127.0.0.1:5000
```

## 🤖 Machine Learning

This project explores the following Machine Learning algorithms:

- Logistic Regression
- Random Forest Classifier

The trained model is saved using Joblib and loaded into the Flask application to generate predictions.

## 📊 Dataset Information

The project uses a synthetic healthcare dataset containing 100,000 records.

### Dataset Features

- Patient ID
- Age
- Gender
- Height
- Weight
- Blood Pressure
- Heart Rate
- Blood Sugar
- Cholesterol
- Smoking
- Family History
- BMI
- Health Risk

The dataset and target labels are artificially generated for learning and demonstration purposes.

## 🔮 Future Enhancements

- AWS cloud deployment.
- Docker containerization.
- CI/CD pipeline integration.
- Cloud-based database integration.
- Improved healthcare analytics.
- Responsive user interface.

## 👨‍💻 Author

**Uppili Dileep**

GitHub: https://github.com/uppilidileep-code

Project Repository: https://github.com/uppilidileep-code/Advanced-Healthcare-AI-Platform

## 📜 Disclaimer

This project is developed for educational and demonstration purposes only. It does not provide medical advice, diagnosis, or treatment recommendations. The dataset is synthetic, and predictions are not medically validated.