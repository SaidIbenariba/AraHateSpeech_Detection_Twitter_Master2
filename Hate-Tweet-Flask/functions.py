import pyarabic.araby as araby
import re
import torch
import torch.nn.functional as F
import joblib
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from arabert import ArabertPreprocessor

# Load stopwords safely
try:
    stopwords = set(line.strip() for line in open('stop_words_arabic.csv', 'r', encoding='utf-8'))
except FileNotFoundError:
    stopwords = set()

# --- PREPROCESSING FUNCTIONS ---

# def normalize_arabic(text):
#     steps = []
#     steps.append({"name": "Original Text", "text": text})
    
#     # Basic cleaning for traditional ML models (SVC/CNN)
#     text = araby.strip_tashkeel(text)
#     text = araby.strip_tatweel(text)
#     text = re.sub("[إأآا]", "ا", text)
#     text = re.sub("ة", "ه", text)
#     text = re.sub("ي", "ى", text)
#     steps.append({"name": "Normalization", "text": text})
    
#     text = re.sub(r"@[\w]*", '', text) 
#     text = re.sub(r'#[\w]*', '', text) 
#     text = re.sub(r'(https?://\S+|www\.\S+)', '', text)
#     steps.append({"name": "Noise Removal", "text": text})
    
#     text = re.sub(r'[^\u0600-\u06FF\s]', '', text) # Remove non-arabic (emojis/latin)
    
#     words = text.split()
#     text = ' '.join([w for w in words if w not in stopwords])
#     steps.append({"name": "Stopwords Removal", "text": text})
    
#     return text, steps
def normalize_arabic(text):
    """
    Research-Grade Preprocessing Pipeline.
    Preserves both Arabic and Latin scripts (Arabizi) to leverage 
    MorrBERT's high performance on Latin-scripted Moroccan Darija.
    """
    steps = []
    steps.append({"name": "Original Text", "text": text})
    
    # 1. Noise Removal: Links, Mentions (@), and Hashtags (#)
    # Essential to remove these first so they don't interfere with language patterns.
    text = re.sub(r'''(?i)\b((?:https?://|www\d{0,3}[.]|[a-z0-9.\-]+[.][a-z]{2,4}/)(?:[^\s()<>]+|\(([^\s()<>]+|(\([^\s()<> minor]+\)))*\))+(?:\(([^\s()<>]+|(\([^\s()<> minor]+\)))*\)|[^\s`!()\[\]{};:'".,<>?«»“”‘’]))''', '', text)
    text = re.sub(r"@[\w]*", '', text)
    text = re.sub(r"#[\w]*", '', text)
    steps.append({"name": "Noise Removal", "text": text})
    
    # 2. Character De-flooding (e.g., "bzaaaaaf" -> "bzaaf" / "بزاااااف" -> "بزاف")
    # This applies to both scripts and is vital for social media informal text.
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    steps.append({"name": "Character De-flooding", "text": text})
    
    # 3. Arabic Script Normalization
    # Standardizing Arabic letters for the MSA-focused models (AraBERT/SVC).
    text = araby.strip_tashkeel(text)
    text = araby.strip_tatweel(text)
    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ة", "ه", text)
    text = re.sub("[يى]", "ي", text)
    steps.append({"name": "Arabic Script Normalization", "text": text})
    
    # 4. Multi-Script Filtering (Preserving Arabizi & Arabic)
    # We remove emojis, punctuation, and symbols, but KEEP:
    # - Arabic characters (\u0600-\u06FF)
    # - Latin characters (a-zA-Z)
    # - Numbers (0-9) because they act as letters in Arabizi (e.g., 3, 7, 9)
    text = re.sub(r'[^a-zA-Z0-9\u0600-\u06FF\s]', ' ', text)
    
    # Clean up extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    steps.append({"name": "Preserve Alphanumeric (Arabizi)", "text": text})
    
    # 5. Stopwords Removal
    # Note: This will mostly affect Arabic script as MSA stopword lists 
    # rarely contain Latin-scripted Darija words.
    words = text.split()
    text = ' '.join([w for w in words if w not in stopwords])
    steps.append({"name": "Stopwords Filtering", "text": text})
    
    return text, steps

# --- MODEL WRAPPERS ---

class MultiModelPredictor:
    def __init__(self):
        print("Initializing Research Ensemble System...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. AraBERT Twitter (Generalist)
        self.bert_path = "./models/arabert_twitter"
        self.bert_tokenizer = AutoTokenizer.from_pretrained(self.bert_path)
        self.bert_model = AutoModelForSequenceClassification.from_pretrained(self.bert_path)
        self.bert_prep = ArabertPreprocessor(model_name="aubmindlab/bert-base-arabertv02-twitter")
        self.bert_model.to(self.device).eval()
        
        # 2. Moccarabert (Darija Specialist) - ADDED
        try:
            self.mocc_path = "./models/morrbert_darija"
            self.mocc_tokenizer = AutoTokenizer.from_pretrained(self.mocc_path)
            self.mocc_model = AutoModelForSequenceClassification.from_pretrained(self.mocc_path)
            self.mocc_model.to(self.device).eval()
        except Exception as e:
            print(f"Warning: Moccarabert not loaded: {e}")
            self.mocc_model = None

        # 3. LinearSVC
        try:
            self.svc_model = joblib.load('./models/arHate_linearsvc.joblib')
            self.tfidf = joblib.load('./models/arHate_tfidf.joblib')
        except: self.svc_model = None

        # 4. CNN
        try:
            self.cnn_model = load_model('./models/nlp_cnn_model.keras')
            with open('./models/cnn_tokenizer.pkl', 'rb') as f:
                self.cnn_tokenizer = pickle.load(f)
        except: self.cnn_model = None

    def get_bert_probs(self, text, model, tokenizer):
        """Helper to get softmax probabilities from a BERT model"""
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)
        return probs.cpu().numpy()[0] # Returns [prob_normal, prob_hate]

    def predict_all(self, raw_text):
        cleaned_text, steps = normalize_arabic(raw_text)
        
        # --- 1. AraBERT Prediction ---
        bert_input = self.bert_prep.preprocess(raw_text)
        bert_probs = self.get_bert_probs(bert_input, self.bert_model, self.bert_tokenizer)
        
        # --- 2. Moccarabert Prediction ---
        if self.mocc_model:
            mocc_probs = self.get_bert_probs(raw_text, self.mocc_model, self.mocc_tokenizer)
        else:
            mocc_probs = bert_probs # Fallback if Moccabert is missing

        # --- 3. Ensemble Soft Voting (Weighted Average) ---
        # Research weight: 0.4 AraBERT (General) + 0.6 Moccabert (Dialect Specialist)
        w_ara, w_mocc = 0.4, 0.6
        ensemble_hate_prob = (w_ara * bert_probs[1]) + (w_mocc * mocc_probs[1])
        ensemble_label = "Hate" if ensemble_hate_prob > 0.5 else "Not Hate"

        # --- 4. LinearSVC Prediction ---
        svc_label, svc_conf = "Not Hate", 0.5
        if self.svc_model:
            vec = self.tfidf.transform([cleaned_text])
            svc_idx = self.svc_model.predict(vec)[0]
            svc_label = "Hate" if svc_idx == 1 else "Not Hate"
            # Use decision function for confidence
            svc_conf = float(self.svc_model.decision_function(vec)[0])
            svc_conf = 1 / (1 + np.exp(-svc_conf)) # Sigmoid to get 0-1 range

        # --- 5. CNN Prediction ---
        cnn_label, cnn_conf = "Not Hate", 0.5
        if self.cnn_model:
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            seq = self.cnn_tokenizer.texts_to_sequences([cleaned_text])
            pad = pad_sequences(seq, maxlen=100, padding='post')
            cnn_conf = float(self.cnn_model.predict(pad, verbose=0)[0][0])
            cnn_label = "Hate" if cnn_conf > 0.5 else "Not Hate"

        # --- Final Results Construction ---
        return {
            "ensemble": ensemble_label,
            "ensemble_score": round(ensemble_hate_prob, 4),
            "bert": {
                "label": "Hate" if bert_probs[1] > 0.5 else "Not Hate",
                "conf": round(float(np.max(bert_probs)), 4)
            },
            "mocc": {
                "label": "Hate" if mocc_probs[1] > 0.5 else "Not Hate",
                "conf": round(float(np.max(mocc_probs)), 4)
            },
            "svc": {
                "label": svc_label,
                "conf": round(svc_conf, 4)
            },
            "cnn": {
                "label": cnn_label,
                "conf": round(cnn_conf, 4)
            },
            "steps": steps,
            "cleaned_text": cleaned_text
        }
