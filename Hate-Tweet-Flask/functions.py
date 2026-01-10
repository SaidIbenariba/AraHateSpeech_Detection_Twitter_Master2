import pyarabic.araby as araby 
import re 
from farasa.stemmer import FarasaStemmer 
from transformers  import AutoTokenizer, AutoModelForSequenceClassification
import torch 
import torch.nn.functional  as F 
from arabert import ArabertPreprocessor

stopwords = set(line.strip() for line in open('../src/stop_words_arabic.csv', 'r', encoding='utf-8')) 

# Character normalization functions 
def remove_tachckel(text) : 
    text = araby.strip_tashkeel(text) 
    return text 

def normalize_alif(text) : 
    text = re.sub("[إأآا]", "ا", text) 
    return text 

def normalize_lamalef(text) : 
    text = re.sub("لا", "ل ا", text) 
    return text 
def normalize_teh_marbouta(text) : 
    text = re.sub("ة", "ه", text) 
    return text
def normalize_yeh(text) : 
    text = re.sub("ي", "ى", text) 
    return text

def remove_tatweel(text) : 
    text = araby.strip_tatweel(text) 
    return text 

def normalize_spellerrors(text): 
    text = re.sub("گ", "ك", text) 
    text = re.sub("ڤ", "ف", text) 
    text = re.sub("چ", "ت", text) 
    text = re.sub(u'[%s]' % araby.ALEF_MAKSURA, araby.YEH, text)
    return text     
def remove_word_repetition(text) : 
    pattern = re.compile(r'*(\b\w+\b)( \1\b)+', re.IGNORECASE) 
    return pattern.sub(r'\1', text) 

# Remove Icons 
pattern = re.compile("["
         u"\U0001F600-\U0001F64F"  # emoticons
         u"\U0001F300-\U0001F5FF"  # symbols & pictographs
         u"\U0001F680-\U0001F6FF"  # transport & map symbols
         u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
         u"\U00002702-\U000027B0"
         u"\U000024C2-\U0001F251"
         "]+", flags=re.UNICODE)
def remove_icons(text) : 
    text = pattern.sub('', text) 
    return text

def remove_usernames(text):
    text = re.sub(r"@[\w]*", '', text)
    return text

def remove_hashtags(text):
    text = re.sub(r"#[\w]*", '', text)
    return text

def remove_mentions_hashtags_punctuations(text) :
    text = re.sub(r'@\w+','', text) # remove mentions 
    text = re.sub(r'\#\w+', '', text) # remove hashtags 
    # text = re.sub(r'[^\w\s]', '', text) # remove punctuations 
    return text

def remove_urls(text) : 
    text = re.sub(r'(https?://\S+|www\.\S+)', '', text, flags=re.IGNORECASE) # remove URLs  
    return text 

def text_cleaning(text) : 
    text = re.sub(r'[.,\"،\/#!$%\^&\*;:{}=\-_`~()?؟﴾﴿]',' ',text) # punctuations removal 
    text = re.sub(r'[\u0660-\u0669]+', '', text)  # remove numbers arabic 
    text = re.sub(r'[0-9]+', '', text) # remove latin numbers
    text = re.sub(r'_', ' ', text) # remove underscore
    text = re.sub(r'\s+', ' ', text) # remove extra spaces whitespaces 
    return text 

def remove_english_letters(text) : 
    ENGLISH_CHARS = r'\b(?<!urllink\b|mention\b)[A-Za-z]+\b'
    text = re.sub(ENGLISH_CHARS, '', text)
    return text 

def remove_stopwords(text) : 
    words = text.split() 
    filtered_words = [word for word in words if word not in stopwords] 
    return ' '.join(filtered_words)

# stemmer = FarasaStemmer() 

def preprocess_tweet(tweet):
    text = remove_tachckel(tweet) 
    text = normalize_alif(text) 
    text = normalize_lamalef(text) 
    text = normalize_teh_marbouta(text) 
    text = normalize_yeh(text) 
    text = remove_tatweel(text) 
    text = normalize_spellerrors(text) 
    text = remove_icons(text)
    text = remove_usernames(text) 
    text = remove_hashtags(text) 
    text = remove_urls(text) 
    # text = remove_english_letters(text) 
    text = remove_stopwords(text) 
    text = text_cleaning(text)
    # text = stemmer.stem(text) 
    return text 



class HateSpeechPredictor:
    def __init__(self, model_path, model_name): 
        # Load tokenizer and model from the local folder
        self.tokenizer = AutoTokenizer.from_pretrained(model_path) 
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        
        # Initialize Preprocessor
        self.prep = ArabertPreprocessor(model_name=model_name)
        
        # Set model to evaluation mode (important for dropout/batchnorm)
        self.model.eval()
        
        # Mapping labels (ensure this order matches your training)
        self.labels = ["Not Hate", "Hate"] 
        
        # Move to GPU if available (optional but recommended for speed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(self.device)

    def predict(self, text): 
        # 1. Preprocess the text using the AraBERT preprocessor
        # (It handles emoji replacement, URL removal, and segmentation)
        clean_text = self.prep.preprocess(text)
        
        # 2. Tokenize the clean text
        # We use return_tensors="pt" to get PyTorch tensors
        inputs = self.tokenizer(
            clean_text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=128
        ).to(self.device) # Move inputs to the same device as model

        # 3. Model Inference
        with torch.no_grad(): # Disable gradient calculation for inference (saves memory)
            outputs = self.model(**inputs)
        
        # 4. Post-processing
        # Get probabilities using Softmax
        probs = F.softmax(outputs.logits, dim=-1)
        
        # Get the index of the highest probability
        confidence, prediction_idx = torch.max(probs, dim=-1)
        
        # Convert tensors to standard Python types
        prediction_idx = prediction_idx.item()
        confidence = confidence.item()

        return {
            "text": text,
            "label": self.labels[prediction_idx],
            "confidence": round(confidence, 4),
            "preprocessed_text": clean_text
        }

# --- Example of how to use it ---
# predictor = HateSpeechPredictor("./production_models/arabert_twitter")
# result = predictor.predict("اللعنة عليك") 
# print(f"Result: {result['label']} ({result['confidence'] * 100}%)")

def prediction(tweet): 
    predictor = HateSpeechPredictor("./models/arabert_twitter", "aubmindlab/bert-base-arabertv02-twitter")
    tweet_pre = preprocess_tweet(tweet) 
    pred_label = predictor.predict(tweet_pre)
    return pred_label


# def preprocess_tweet(df) : 
#     tmp = [] 
#     for line in df: 
#         text = remove_tachckel(line) 
#         text = normalize_alif(text) 
#         text = normalize_lamalef(text) 
#         text = normalize_teh_marbouta(text) 
#         text = normalize_yeh(text) 
#         text = remove_tatweel(text) 
#         text = normalize_spellerrors(text) 
#         text = remove_icons(text)
#         text = remove_usernames(text) 
#         text = remove_hashtags(text) 
#         text = remove_urls(text) 
#         # text = remove_english_letters(text) 
#         text = remove_stopwords(text) 
#         text = text_cleaning(text)
#         # text = stemmer.stem(text) 
#         tmp.append(text) 
#     return tmp


# dataset_preprocessed = preprocess_tweet(df['Tweet'])
# df['Tweet'] = dataset_preprocessed
# df.rename(columns={"Tweet":"texts"}, inplace=True)
# df.rename(columns={"Class":"data_labels"}, inplace=True)



# dataset_preprocessed = preprocess_tweet(df["Tweet"])
# df["Tweet"] = dataset_preprocessed
# df.rename(columns={"Class":"label"}, inplace=True)
# df.rename(columns={"Tweet":"text"}, inplace=True )
# df.head() 
# #script conversation arabizi to arabic script 
# ## search on articles working on this problem 
# df.to_csv("../datasets/arHateDataset_pre.csv")


