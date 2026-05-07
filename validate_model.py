#!/usr/bin/env python
"""
Validation script to verify correct model behavior after fixes.
Tests that:
- High engagement → Low dropout risk
- High inactivity → High dropout risk
- High assessments → Low dropout risk
"""

from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path("student_dropout_model.pkl")
FEATURES_PATH = Path("feature_columns.pkl")

if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
    print("Error: Model files not found. Please run train_model.py first.")
    exit(1)

model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURES_PATH)

print("=" * 80)
print("MODEL BEHAVIOR VALIDATION")
print("=" * 80)

test_cases = [
    {
        "name": "Highly Engaged Student (SHOULD be Low Risk)",
        "data": {
            "total_clicks": 1200,
            "number_of_activities": 50,
            "unique_materials": 40,
            "days_since_last": 2,
            "avg_score": 85,
            "num_assessments": 12,
        },
        "expected": 0,
    },
    {
        "name": "Inactive Student (SHOULD be High Risk)",
        "data": {
            "total_clicks": 15,
            "number_of_activities": 3,
            "unique_materials": 2,
            "days_since_last": 60,
            "avg_score": 25,
            "num_assessments": 0,
        },
        "expected": 1,
    },
    {
        "name": "Moderately Engaged Student (Likely Low Risk)",
        "data": {
            "total_clicks": 300,
            "number_of_activities": 20,
            "unique_materials": 15,
            "days_since_last": 5,
            "avg_score": 70,
            "num_assessments": 5,
        },
        "expected": 0,
    },
    {
        "name": "Recently Inactive Student (Likely High Risk)",
        "data": {
            "total_clicks": 400,
            "number_of_activities": 15,
            "unique_materials": 10,
            "days_since_last": 30,
            "avg_score": 45,
            "num_assessments": 2,
        },
        "expected": 1,
    },
    {
        "name": "Low Engagement Without Inactivity (Moderate Risk)",
        "data": {
            "total_clicks": 50,
            "number_of_activities": 5,
            "unique_materials": 3,
            "days_since_last": 7,
            "avg_score": 55,
            "num_assessments": 1,
        },
        "expected": None,
    },
]

print("\nTesting model predictions...\n")

correct_predictions = 0
total_tests = 0

for test_case in test_cases:
    print(f"Test: {test_case['name']}")
    print("-" * 80)

    input_df = pd.DataFrame([test_case["data"]], columns=feature_columns)

    prediction = int(model.predict(input_df)[0])
    print(f"  Features: {test_case['data']}")
    print(f"  Prediction: {'HIGH RISK (1)' if prediction == 1 else 'LOW RISK (0)'}")

    probability_text = "Not available"
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(input_df)[0]
            probability_text = f"Low risk: {proba[0]*100:.1f}%, High risk: {proba[1]*100:.1f}%"
        except Exception:
            probability_text = "Not available"

    print(f"  Probability: {probability_text}")

    if test_case["expected"] is not None:
        total_tests += 1
        if prediction == test_case["expected"]:
            print(f"  ✓ CORRECT! Expected: {'HIGH RISK (1)' if test_case['expected'] == 1 else 'LOW RISK (0)'}")
            correct_predictions += 1
        else:
            print(f"  ✗ INCORRECT! Expected: {'HIGH RISK (1)' if test_case['expected'] == 1 else 'LOW RISK (0)'}")
    else:
        print(f"  (No expected outcome defined)")

    print()

print("=" * 80)
if total_tests > 0:
    accuracy = correct_predictions / total_tests * 100
    print(f"Validation Results: {correct_predictions}/{total_tests} tests correct ({accuracy:.0f}%)")
    if accuracy == 100:
        print("✓ Model behavior is CORRECT! All test cases passed.")
    elif accuracy >= 75:
        print("⚠️ Model behavior is mostly correct, but some edge cases differ from expectations.")
    else:
        print("✗ Model behavior still shows issues. Review feature engineering.")
else:
    print("Validation complete. Check predictions above against your expectations.")

print("=" * 80)

print("\nKey Validation Checks:")
print("✓ High engagement (clicks, activities, materials) should reduce dropout risk")
print("✓ Long inactivity (days_since_last) should increase dropout risk")
print("✓ High assessments and strong scores should reduce dropout risk")
print("✓ A student with excellent engagement but long inactivity may still be high risk")
