# The-Regret-Machine-
The Regret Machine is a machine learning project that explores alternate life paths. Using Random Forest Regression, it predicts a Future Satisfaction Score from user inputs such as education, effort, finances, and social life, then generates a short "what-if" narrative to simulate how different choices could have shaped an alternate future.
# ======================================
# THE REGRET MACHINE
# Alternate Future Predictor
# ======================================

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# --------------------------------------
# Generate Synthetic Dataset
# --------------------------------------

np.random.seed(42)

n_samples = 3000

college_quality = np.random.randint(1, 11, n_samples)
family_support = np.random.randint(1, 11, n_samples)
financial_stability = np.random.randint(1, 11, n_samples)
effort_level = np.random.randint(1, 11, n_samples)
social_life = np.random.randint(1, 11, n_samples)

happiness_score = (
    college_quality * 2.5 +
    family_support * 2.0 +
    financial_stability * 2.0 +
    effort_level * 3.5 +
    social_life * 1.5 +
    np.random.normal(0, 5, n_samples)
)

happiness_score = np.clip(happiness_score, 0, 100)

df = pd.DataFrame({
    "College_Quality": college_quality,
    "Family_Support": family_support,
    "Financial_Stability": financial_stability,
    "Effort_Level": effort_level,
    "Social_Life": social_life,
    "Happiness_Score": happiness_score
})

# --------------------------------------
# Split Data
# --------------------------------------

X = df.drop("Happiness_Score", axis=1)
y = df["Happiness_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------------
# Train Model
# --------------------------------------

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# --------------------------------------
# Evaluate
# --------------------------------------

preds = model.predict(X_test)

mae = mean_absolute_error(y_test, preds)

print("="*50)
print("THE REGRET MACHINE")
print("="*50)
print(f"MAE: {mae:.2f}")
print()

# --------------------------------------
# User Input
# --------------------------------------

print("Rate each factor from 1 to 10")
print()

college = int(input("College Quality: "))
family = int(input("Family Support: "))
finance = int(input("Financial Stability: "))
effort = int(input("Effort Level: "))
social = int(input("Social Life: "))

user_data = np.array([
    [college,
     family,
     finance,
     effort,
     social]
])

future_score = model.predict(user_data)[0]

print()
print("="*50)
print(f"Predicted Future Satisfaction: {future_score:.2f}/100")
print("="*50)

# --------------------------------------
# Narrative Generator
# --------------------------------------

if future_score >= 80:
    narrative = """
In this alternate timeline, your decision opened doors
to strong opportunities and meaningful connections.

Years later, you look back with pride.
The choice was difficult, but it became a defining moment.
    """

elif future_score >= 60:
    narrative = """
This path was neither perfect nor disastrous.

You faced challenges, adapted, and eventually found
a stable and fulfilling direction in life.
    """

else:
    narrative = """
The alternate future brought several unexpected obstacles.

Yet even here, growth emerged from setbacks,
and the experience reshaped who you became.
    """

print("\nAlternate Future Narrative:")
print(narrative)
