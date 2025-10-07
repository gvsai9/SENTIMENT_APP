# --- IMPORTS ---
from transformers import pipeline
import streamlit as st
import pandas as pd

# --- I. MODEL CACHING (Loads only once per session) ---

@st.cache_resource
def load_sentiment_model():
    """
    Load and cache the multi-emotion sentiment analysis model (DistilRoBERTa-base).
    The model predicts 7 emotions: anger, disgust, fear, joy, neutral, sadness, surprise.
    """
    st.info("Loading Sentiment Model (j-hartmann/emotion-english-distilroberta-base)...")
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None
    )

sa_model = load_sentiment_model()

@st.cache_resource
def load_text_generation_model():
    """
    Load and cache the instruction-tuned Text Generation model (TinyLlama 1.1B Chat).
    """
    st.info("Loading Instruction-Tuned Text Generation Model (TinyLlama 1.1B Chat)...")
    return pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")

tg_model = load_text_generation_model()

# --- II. CORE LOGIC FUNCTIONS ---

def create_prompt(sentiment_label, user_topic, max_tokens):
    """
    Generates a structured prompt enforcing the emotional tone and output length.
    """
    system_instruction = (
        f"You are a Senior Career Communications Specialist for a global IT Staffing company. "
        f"Your task is to write a single, coherent, professional paragraph. "
        f"The text MUST be written in an EXCLUSIVELY **{sentiment_label.upper()}** tone, "
        f"and must not contain any other emotion."
    )
    contextual_input = f"The topic for the paragraph is: '{user_topic}'"
    primer = (
        f"### Instruction: Based on the context, generate a professional, descriptive paragraph "
        f"up to {max_tokens} tokens long, maintaining the required **{sentiment_label.upper()}** tone."
        f"\n\n### Generated Paragraph: "
    )
    return f"{system_instruction}\n\n{contextual_input}\n\n{primer}"


def detect_sentiment(text):
    """Executes SA model, finds top sentiment, and formats scores for visualization."""
    if not text.strip():
        return "neutral", None
    raw_scores = sa_model(text)[0]  # Access inner list
    top_sentiment = max(raw_scores, key=lambda x: x['score'])['label']
    df = pd.DataFrame(raw_scores)
    df = df.rename(columns={'label': 'Emotion', 'score': 'Confidence'})
    df = df.sort_values(by='Confidence', ascending=False)
    return top_sentiment, df


def generate_text(sentiment_label, user_prompt, max_tokens):
    """Executes TG model with the structured prompt."""
    full_prompt = create_prompt(sentiment_label, user_prompt, max_tokens)
    response = tg_model(
        full_prompt,
        max_new_tokens=max_tokens,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tg_model.tokenizer.eos_token_id,
        return_full_text=False
    )
    return response[0]['generated_text']

# --- III. SESSION STATE INITIALIZATION ---

if 'detected_sentiment' not in st.session_state:
    st.session_state.detected_sentiment = "neutral"
if 'generation_output' not in st.session_state:
    st.session_state.generation_output = ""
if 'sentiment_scores_df' not in st.session_state:
    st.session_state.sentiment_scores_df = None
if 'max_length' not in st.session_state:
    st.session_state.max_length = 150
if 'manual_sentiment' not in st.session_state:
    st.session_state.manual_sentiment = "Auto-Detect"

# --- IV. FRONTEND LAYOUT AND EXECUTION ---

st.title("Sentiment-Driven AI Text Generator (ECNG Prototype)")
st.write("Generates professional text conditioned on a 7-dimensional emotional tone.")

# Sidebar Controls
st.sidebar.header("Generation Controls")
st.session_state.max_length = st.sidebar.slider(
    "Max Output Length (Tokens)",
    min_value=50, max_value=500,
    value=st.session_state.max_length,
    step=10
)

# Define sentiment options
sentiment_options = ["Auto-Detect", "anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
st.session_state.manual_sentiment = st.sidebar.select_slider(
    "Manual Sentiment Override",
    options=sentiment_options,
    value=st.session_state.manual_sentiment
)

# Primary Input
user_input = st.text_area(
    "Enter your prompt for the AI Text Generator:", height=100
)

if st.button("Generate Sentiment-Aligned Text", type="primary"):
    if not user_input:
        st.warning("Please enter a prompt to begin generation.")
    else:
        with st.spinner("Analyzing sentiment and generating text..."):
            top_sentiment, scores_df = detect_sentiment(user_input)
            st.session_state.sentiment_scores_df = scores_df
            if st.session_state.manual_sentiment == "Auto-Detect":
                final_sentiment = top_sentiment
            else:
                final_sentiment = st.session_state.manual_sentiment
            st.session_state.detected_sentiment = final_sentiment
            generated_text = generate_text(
                final_sentiment,
                user_input,
                st.session_state.max_length
            )
            st.session_state.generation_output = generated_text

# --- V. OUTPUT PRESENTATION AND VISUALIZATION ---

if st.session_state.generation_output:
    st.header("Generated Text")
    st.markdown(f"**Conditioning Sentiment Used:** :blue[{st.session_state.detected_sentiment.upper()}]")
    st.success(st.session_state.generation_output)

if st.session_state.sentiment_scores_df is not None:
    st.subheader("Sentiment Confidence Scores (Diagnostic)")
    st.write("Confidence distribution across the 7-emotion framework.")
    st.bar_chart(
        st.session_state.sentiment_scores_df.set_index('Emotion'),
        use_container_width=True
    )