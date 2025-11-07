import streamlit as st
import joblib

# Load trained model
model = joblib.load("baseline_tfidf_lr.pkl")

# Page configuration
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Title and description
st.title("📰 Fake News Detector")
st.markdown(
    """
    Enter a news article or headline below, and the model will analyze its authenticity based on linguistic patterns.
    """
)

# Input area
text = st.text_area("✍️ Enter a news article or headline:", height=200)

# When user clicks button
if st.button("🔍 Analyze"):
    if text.strip() == "":
        st.warning("⚠️ Please enter some text before analyzing.")
    else:
        # Predict
        pred = model.predict([text])[0]
        prob = model.predict_proba([text])[0][1]  # probability of being fake
        
        # Interpret prediction
        label = "🟩 REAL NEWS" if pred == 0 else "🟥 FAKE NEWS"
        st.subheader(f"Prediction: {label}")
        st.write(f"**Fake Probability:** {prob:.2f}")

        # Confidence bar
        st.progress(prob)
        
        # Add explanation
        if pred == 1:
            st.info("⚠️ This article contains linguistic patterns often found in fake or unreliable sources.")
        else:
            st.success("✅ This article resembles reliable reporting styles (based on training data).")

# Footer
st.markdown("---")
st.caption("Model: TF-IDF + Logistic Regression | Dataset: WELFake (Kaggle) | Built by Ashish Dubey 💡")
