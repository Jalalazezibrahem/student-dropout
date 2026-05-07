import pandas as pd

# =========================
# 1) Read files
# =========================
student_vle = pd.read_csv(r"C:\Users\Dell\Downloads\archive (9)\studentVle.csv")
student_assessment = pd.read_csv(r"C:\Users\Dell\Downloads\archive (9)\studentAssessment.csv")
student_info = pd.read_csv(r"C:\Users\Dell\Downloads\archive (9)\studentInfo.csv")

# =========================
# 2) Features from studentVle.csv
# =========================
vle_features = (
    student_vle
    .groupby("id_student")
    .agg(
        total_clicks=("sum_click", "sum"),
        number_of_activities=("id_site", "count"),
        unique_materials=("id_site", "nunique"),
        last_date=("date", "max")
    )
    .reset_index()
)

# في OULAD التاريخ عبارة عن رقم يوم داخل الكورس
current_day = student_vle["date"].max()

vle_features["days_since_last"] = current_day - vle_features["last_date"]

# إذا لا تريد last_date في التدريب احذفه
vle_features = vle_features.drop(columns=["last_date"])


# =========================
# 3) Features from studentAssessment.csv
# =========================
assessment_features = (
    student_assessment
    .groupby("id_student")
    .agg(
        avg_score=("score", "mean"),
        num_assessments=("id_assessment", "count")
    )
    .reset_index()
)


# =========================
# 4) Output / Label from studentInfo.csv
# =========================
labels = student_info[["id_student", "final_result"]].copy()

labels["dropout"] = labels["final_result"].apply(
    lambda x: 1 if x == "Withdrawn" else 0
)

labels = labels.drop(columns=["final_result"])


# =========================
# 5) Merge all features
# =========================
dataset = labels.merge(vle_features, on="id_student", how="left")
dataset = dataset.merge(assessment_features, on="id_student", how="left")


# =========================
# 6) Handle missing values
# =========================
dataset = dataset.fillna(0)


# =========================
# 7) Save final dataset
# =========================
dataset.to_csv("student_dropout_dataset.csv", index=False)

print(dataset.head())
print(dataset.shape)
X = dataset[
    [
        "total_clicks",
        "number_of_activities",
        "unique_materials",
        "days_since_last",
        "avg_score",
        "num_assessments"
    ]
]
y = dataset["dropout"]
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.linear_model import (
    LogisticRegression,
    SGDClassifier,
    Perceptron,
    PassiveAggressiveClassifier,
    RidgeClassifier
)
from sklearn.svm import LinearSVC


# ضع بياناتك هنا
# X = الخصائص
# y = التصنيفات

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SGD Classifier": SGDClassifier(),
    "Perceptron": Perceptron(),
    "Passive Aggressive": PassiveAggressiveClassifier(),
    "Ridge Classifier": RidgeClassifier(),
    "Linear SVC": LinearSVC(max_iter=5000)
}

results = {}
trained_models = {}

for name, model_instance in models.items():
    accuracies = []

    for i in range(5):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=i,
            stratify=y
        )

        model_instance.fit(X_train, y_train)
        y_pred = model_instance.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        accuracies.append(acc)

    avg_accuracy = np.mean(accuracies)
    results[name] = avg_accuracy

# اختيار الأفضل
best_model_name = max(results, key=results.get)

# إعادة تدريب أفضل نموذج على كامل البيانات
model = models[best_model_name]
model.fit(X, y)

print("نتائج النماذج:")
for name, acc in results.items():
    print(f"{name}: {acc:.4f}")

print("\nأفضل خوارزمية:")
print(f"{best_model_name} بدقة: {results[best_model_name]:.4f}")

import joblib
import pandas as pd

# تحميل الموديل

# نفس أسماء الأعمدة التي تدرب عليها الموديل
feature_columns = [
    "total_clicks",
    "number_of_activities",
    "unique_materials",
    "days_since_last",
    "avg_score",
    "num_assessments"
]

# =========================
# أدخل بيانات طالب للتجربة
# =========================
student_data = {
    "total_clicks": 25,
    "number_of_activities": 8,
    "unique_materials": 3,
    "days_since_last": 18,
    "avg_score": 40,
    "num_assessments": 1
}

# تحويل البيانات إلى DataFrame
input_df = pd.DataFrame([student_data], columns=feature_columns)

# التنبؤ
prediction = model.predict(input_df)[0]

# احتمال الانسحاب
probability = model.predict_proba(input_df)[0][1]

# عرض النتيجة
if prediction == 1:
    result = "High Risk -The student is at risk of withdrawing."
else:
    result = "Low Risk - The student is not at risk of withdrawal"

print("Prediction:", prediction)
print("Dropout Probability:", round(probability, 2))
print("Result:", result)