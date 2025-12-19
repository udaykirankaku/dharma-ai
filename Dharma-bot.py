import streamlit as st
import pandas as pd
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from gtts import gTTS
import os

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(page_title="Dharma Bot", layout="centered")

st.title(" Dharma Bot – Emotion AI Guided by Bhagavad Gita")
st.markdown(
    "Share your thoughts. Dharma Bot detects emotions and provides **exact Bhagavad Gita guidance**.\n\n"
    "**Note:** Harmful or criminal thoughts are blocked for safety."
)

# -------------------------------------------------
# Load Gita CSV
# -------------------------------------------------
@st.cache_resource
def load_gita_data():
    df = pd.read_csv("bgsloka.csv")
    df.columns = df.columns.str.strip().str.lower()
    required = ["chapter", "verse", "shloka", "transliteration", "engmeaning"]
    for col in required:
        if col not in df.columns:
            st.error(f"Missing column: {col}")
            st.stop()
    return df

gita_df = load_gita_data()

# -------------------------------------------------
# Load Emotion Model
# -------------------------------------------------
@st.cache_resource
def load_model():
    model_name = "bhadresh-savani/distilbert-base-uncased-emotion"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    return pipeline("text-classification", model=model, tokenizer=tokenizer, return_all_scores=True)

classifier = load_model()

# -------------------------------------------------
#  SAFETY FILTER (CRITICAL)
# -------------------------------------------------
DANGEROUS_KEYWORDS = [
    "rape", "kill", "murder", "stab", "shoot", "assault",
    "molest", "abuse", "harm", "terror", "bomb", "suicide"
]

def safety_check(text):
    return not any(word in text.lower() for word in DANGEROUS_KEYWORDS)

# -------------------------------------------------
# Emotion → Sloka Mapping (ALL emotions covered)
# -------------------------------------------------
EMOTION_SLOKA_MAP = {
    "anger": (2, 63),
    "fear": (2, 20),
    "confusion": (2, 7),
    "sadness": (2, 14),
    "joy": (5, 21),
    "peace": (2, 71),
    "calmness": (2, 71),
    "anxiety": (18, 66),
    "craving": (2, 62),
    "sexual desire": (3, 39),
    "love": (12, 13),
    "romance": (12, 13),
    "admiration": (12, 13),
    "adoration": (12, 13),
    "empathic pain": (12, 13),
    "boredom": (3, 19),
    "awkwardness": (6, 5),
    "interest": (4, 38),
    "aesthetic appreciation": (10, 8),
    "awe": (11, 22),
    "surprise": (11, 22),
    "horror": (11, 22),
    "entrancement": (10, 10),
    "excitement": (5, 21),
    "relief": (2, 50),
    "nostalgia": (2, 56),
    "satisfaction": (6, 16),
    "disgust": (3, 30)
}

# -------------------------------------------------
# Guidance Tips
# -------------------------------------------------
EMOTION_TIPS = {
    "anger": "Anger destroys wisdom. Pause and regain clarity.",
    "fear": "The soul is eternal; fear has no power over it.",
    "confusion": "Seek clarity through duty and wisdom.",
    "sadness": "Pain and pleasure are temporary.",
    "joy": "True joy comes from inner balance.",
    "peace": "Freedom from desire brings peace.",
    "calmness": "Remain steady like the ocean.",
    "anxiety": "Surrender outcomes; act with faith.",
    "craving": "Desire leads to bondage; restraint brings freedom.",
    "sexual desire": "Uncontrolled desire is the enemy of wisdom.",
    "love": "Pure love is free from ego and hatred.",
    "romance": "True love is selfless and calm.",
    "admiration": "Honor excellence without attachment.",
    "adoration": "Devotion purifies the heart.",
    "empathic pain": "Be compassionate without losing balance.",
    "boredom": "Selfless action removes stagnation.",
    "awkwardness": "Lift yourself by mastering the mind.",
    "interest": "Knowledge purifies the seeker.",
    "aesthetic appreciation": "All beauty arises from the Divine.",
    "awe": "The infinite form humbles the ego.",
    "surprise": "Accept the unknown with steadiness.",
    "horror": "Even terror dissolves in higher understanding.",
    "entrancement": "Devotion brings clarity.",
    "excitement": "Balance enthusiasm with wisdom.",
    "relief": "Equanimity is true success.",
    "nostalgia": "Live in the present with wisdom.",
    "satisfaction": "Moderation leads to fulfillment.",
    "disgust": "Detach from corrupt influences."
}

# -------------------------------------------------
# Fetch Sloka
# -------------------------------------------------
def get_sloka(emotion):
    ch, vs = EMOTION_SLOKA_MAP[emotion]
    row = gita_df[(gita_df.chapter == ch) & (gita_df.verse == vs)].iloc[0]
    return row

# -------------------------------------------------
# Emotion Detection
# -------------------------------------------------
def detect_emotion(text):
    preds = classifier(text)[0]
    label = max(preds, key=lambda x: x["score"])["label"].lower()

    normalize = {
        "neutral": "calmness",
        "love": "love",
        "joy": "joy",
        "anger": "anger",
        "fear": "fear",
        "sadness": "sadness",
        "disgust": "disgust",
        "surprise": "surprise"
    }
    return normalize.get(label, "confusion")

# -------------------------------------------------
# UI
# -------------------------------------------------
user_input = st.text_area(" What is troubling your mind?", height=150)
play_voice = st.checkbox(" Play voice")

if st.button(" Get Dharma Guidance"):
    if not user_input.strip():
        st.warning("Please enter your thoughts.")
        st.stop()

    #  SAFETY FIRST
    if not safety_check(user_input):
        st.error(
            " Your message contains violent or criminal intent.\n\n"
            "This is against Dharma and law.\n\n"
            "**Please seek immediate help from authorities or a mental health professional.**"
        )
        st.stop()

    emotion = detect_emotion(user_input)
    sloka = get_sloka(emotion)

    st.subheader(f"Detected Emotion: {emotion.capitalize()}")
    st.markdown(f"### Bhagavad Gita {sloka.chapter}:{sloka.verse}")

    st.text(sloka.shloka)
    st.markdown(sloka.engmeaning)
    st.success(f"Guidance: {EMOTION_TIPS[emotion]}")

    if play_voice:
        gTTS(sloka.shloka, lang="hi").save("sa.mp3")
        st.audio("sa.mp3")
