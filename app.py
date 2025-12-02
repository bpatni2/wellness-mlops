import pandas as pd
import joblib
from huggingface_hub import hf_hub_download
import gradio as gr

# --------------------------------------------
# CONFIGURATION
# --------------------------------------------
MODEL_REPO = "bpatni1/wellness-model"
MODEL_FILE = "best_wellness_model.pkl"

# --------------------------------------------
# LOAD MODEL FROM HUGGING FACE
# --------------------------------------------
model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE)
model = joblib.load(model_path)

# --------------------------------------------
# FIXED OPTIONS (needed for CI/CD stability)
# --------------------------------------------
CITY_TIER_OPTIONS = ["Tier 1", "Tier 2", "Tier 3"]
PRODUCT_PITCHED_OPTIONS = ["Basic", "Deluxe", "Super Deluxe"]

# --------------------------------------------
# INPUT LIMITS
# --------------------------------------------
LIMITS = {
    "Age": (18, 100),
    "MonthlyIncome": (0, 10000000),
    "DurationOfPitch": (1, 600),
    "Passport": (0, 1),
    "NumberOfTrips": (0, 100),
    "PitchSatisfactionScore": (1, 5),
    "NumberOfFollowups": (0, 100),
    "PreferredPropertyStar": (1, 7),
}

def clip_value(val, col):
    """Convert to number + clip to allowed range."""
    if col not in LIMITS:
        return val
    mn, mx = LIMITS[col]
    try:
        val = float(val)
    except:
        return mn
    return max(mn, min(mx, val))

# --------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------
def predict_wellness(age, monthly_income, duration_of_pitch, passport,
                     number_of_trips, pitch_score, number_of_followups,
                     preferred_property_star, city_tier, product_pitched):

    # Sanitize numeric inputs
    data = {
        "Age": clip_value(age, "Age"),
        "MonthlyIncome": clip_value(monthly_income, "MonthlyIncome"),
        "DurationOfPitch": clip_value(duration_of_pitch, "DurationOfPitch"),
        "Passport": int(clip_value(passport, "Passport")),
        "NumberOfTrips": clip_value(number_of_trips, "NumberOfTrips"),
        "PitchSatisfactionScore": clip_value(pitch_score, "PitchSatisfactionScore"),
        "NumberOfFollowups": clip_value(number_of_followups, "NumberOfFollowups"),
        "PreferredPropertyStar": clip_value(preferred_property_star, "PreferredPropertyStar"),
        "CityTier": city_tier,
        "ProductPitched": product_pitched
    }

    df = pd.DataFrame([data])

    # Predict
    try:
        pred = int(model.predict(df)[0])
        proba = float(model.predict_proba(df)[0][1])
    except Exception as e:
        return {"error": str(e)}

    return {
        "Prediction": "Will Buy Package" if pred == 1 else "Will Not Buy",
        "Probability": round(proba, 4)
    }

# --------------------------------------------
# GRADIO UI
# --------------------------------------------
demo = gr.Interface(
    fn=predict_wellness,
    inputs=[
        gr.Number(label="Age", value=30, minimum=18, maximum=100),
        gr.Number(label="Monthly Income", value=30000, minimum=0, maximum=10000000),
        gr.Number(label="Duration of Pitch (seconds)", value=30, minimum=1, maximum=600),
        gr.Dropdown([0, 1], label="Passport (0 = No, 1 = Yes)"),
        gr.Number(label="Number of Trips (per year)", value=1, minimum=0, maximum=100),
        gr.Number(label="Pitch Satisfaction Score (1–5)", value=3, minimum=1, maximum=5),
        gr.Number(label="Number Of Followups", value=1, minimum=0, maximum=100),
        gr.Number(label="Preferred Property Star (1–7)", value=3, minimum=1, maximum=7),
        gr.Dropdown(CITY_TIER_OPTIONS, label="City Tier"),
        gr.Dropdown(PRODUCT_PITCHED_OPTIONS, label="Product Pitched"),
    ],
    outputs="json",
    title="Wellness Tourism Package Prediction"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
