import re
import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Spotify Lyrics Genre Classifier", page_icon="🎵", layout="centered")

@st.cache_resource
def init_nlp():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    stop_words = set(stopwords.words("english"))
    stop_words.update({"yeah", "oh", "ooh", "ah", "uh", "na", "la", "chorus", "verse", "intro", "outro"})
    return stop_words, WordNetLemmatizer()

@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

stop_words, lemmatizer = init_nlp()
model, vectorizer = load_artifacts()

def clean_lyrics(text):
    text = str(text).lower()
    text = re.sub(r"\[.*?\]|\(.*?\)", " ", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

st.title("🎵 Spotify Song Lyrics Genre Classifier")
st.markdown("Enter song lyrics below to classify them into **Pop**, **Rap**, **Rock**, **Latin**, **R&B**, or **EDM**.")

demo_samples = {
    "Select a sample lyric...": "",
    "Rap Sample": "Counting up the racks in the studio late night, hustling from the bottom with my crew, spitting bars on the mic till the city wakes up.",
    "Rock Sample": "Turn the amplifier loud, heavy guitars screaming through the midnight rain, broken chains and rebel hearts burning on the highway.",
    "Pop Sample": "Dancing under neon lights with you tonight, heartbeat racing every time you smile, summer love forever on my mind.",
    "R&B Sample": "Slow down baby let the candlelight glow, midnight confessions on the telephone, feeling every touch of your velvet soul.",
}

choice = st.selectbox("Try a quick example (optional):", list(demo_samples.keys()))
lyrics_input = st.text_area("Song Lyrics:", value=demo_samples[choice], height=180, placeholder="Paste lyrics here...")

if st.button("Predict Genre", type="primary", use_container_width=True):
    if len(lyrics_input.strip().split()) < 3:
        st.warning("Please enter at least a few words of song lyrics.")
    else:
        cleaned = clean_lyrics(lyrics_input)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        st.success(f"### Predicted Genre: **{pred.upper()}**")

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vec)[0]
            prob_df = pd.DataFrame({
                "Genre": [c.upper() for c in model.classes_],
                "Confidence (%)": [round(p * 100, 2) for p in probs]
            }).sort_values(by="Confidence (%)", ascending=False)

            st.metric("Confidence Score", f"{prob_df.iloc[0]['Confidence (%)']}%")
            st.bar_chart(prob_df.set_index("Genre"))
