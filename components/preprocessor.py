import os
import re
import math
import string
import logging
from collections import Counter
import streamlit as st

# Setup optimized logger for tracking pipeline streams
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("DocuMindBackend")

# Global Check to gracefully fall back if NLTK is building dependencies dynamically
try:
    import nltk
    from nltk.tokenize import sent_tokenize, word_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    for pkg in ['punkt', 'stopwords', 'punkt_tab']:
        try:
            nltk.data.find(f'tokenizers/{pkg}')
        except LookupError:
            nltk.download(pkg, quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    log.warning("NLTK not found. Transitioning to integrated regular expression fallbacks.")


class DataInputSystem:
    """Manages raw binary and text document ingestion streams securely."""
    @staticmethod
    def extract_from_txt(uploaded_file) -> str:
        try:
            content = uploaded_file.read().decode("utf-8", errors="replace")
            if not content.strip():
                raise ValueError("The uploaded text document contains no data particles.")
            return content.strip()
        except Exception as e:
            raise RuntimeError(f"TXT Reader stream terminated: {str(e)}")

    @staticmethod
    def extract_from_pdf(uploaded_file) -> str:
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(uploaded_file)
            extracted_fragments = []
            for page in reader.pages:
                text_block = page.extract_text()
                if text_block:
                    extracted_fragments.append(text_block)
            
            final_text = "\n".join(extracted_fragments).strip()
            if not final_text:
                raise ValueError("Zero-length string produced. Document may be purely graphical/scanned.")
            return final_text
        except Exception as e:
            raise RuntimeError(f"PDF Parsing pipeline broke down: {str(e)}")


class TextPreprocessor:
    """Performs deep tokenization, cleansing, stop-word elimination, and structural filtering."""
    FALLBACK_STOPS = {
        'a','an','the','and','or','but','in','on','at','to','for','of','with',
        'by','from','is','was','are','were','be','been','have','has','had',
        'do','does','did','will','would','could','should','i','you','he','she',
        'it','we','they','this','that','these','those','which','who','what'
    }

    def __init__(self):
        if NLTK_AVAILABLE:
            self.stop_words = set(stopwords.words('english'))
            self.stemmer = PorterStemmer()
        else:
            self.stop_words = self.FALLBACK_STOPS
            self.stemmer = None

    def get_sentences(self, text: str) -> list:
        if NLTK_AVAILABLE:
            sents = sent_tokenize(text)
        else:
            sents = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sents if len(s.split()) >= 4 and s.strip()]

    def get_words(self, text: str) -> list:
        if NLTK_AVAILABLE:
            return word_tokenize(text.lower())
        return re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())

    def execute_pipeline(self, text: str) -> dict:
        sentences = self.get_sentences(text)
        raw_tokens = self.get_words(text)
        
        # Clean structural noise
        clean_tokens = [t for t in raw_tokens if t not in string.punctuation and not t.isdigit() and len(t) > 2]
        filtered = [t for t in clean_tokens if t not in self.stop_words]
        stemmed = [self.stemmer.stem(t) for t in filtered] if self.stemmer else filtered
        
        return {
            "original_corpus": text,
            "sentences": sentences,
            "filtered_tokens": filtered,
            "clean_tokens": clean_tokens,
            "stemmed_tokens": stemmed
        }


class SummarizationEngine:
    """Hybrid Algorithmic Extractive scoring framework incorporating TF-IDF and positions."""
    def __init__(self, preprocessor: TextPreprocessor):
        self.prep = preprocessor

    def _calculate_freq_weights(self, tokens: list) -> dict:
        counts = Counter(tokens)
        max_frequency = max(counts.values()) if counts else 1
        return {word: count / max_frequency for word, count in counts.items()}

    def _calculate_tfidf_map(self, sentences: list, tokens: list) -> dict:
        total_documents = len(sentences)
        document_frequency = Counter()
        
        for s in sentences:
            unique_words = set(self.prep.get_words(s))
            document_frequency.update(unique_words)
            
        tfidf_table = {}
        for token in set(tokens):
            term_frequency = tokens.count(token) / max(len(tokens), 1)
            inverse_doc_freq = math.log((total_documents + 1) / (document_frequency.get(token, 0) + 1)) + 1
            tfidf_table[token] = term_frequency * inverse_doc_freq
        return tfidf_table

    def _get_positional_multiplier(self, index: int, total_sents: int) -> float:
        if index == 0: return 1.0  # Lead introductory premise
        if index == total_sents - 1: return 0.85  # Absolute terminal conclusion
        if index < total_sents * 0.15: return 0.70  # Introductory context layer
        if index >= total_sents * 0.85: return 0.60  # Concluding trajectory
        return 0.40  # Mid-body developmental sentences

    def score_and_rank(self, processed_data: dict, mode: str) -> list:
        sents = processed_data["sentences"]
        filtered = processed_data["filtered_tokens"]
        if not sents: return []

        frequency_map = self._calculate_freq_weights(filtered)
        tfidf_map = self._calculate_tfidf_map(sents, filtered)
        ranked_matrix = []

        for i, sentence in enumerate(sents):
            sentence_words = [w for w in self.prep.get_words(sentence) if w not in self.prep.stop_words]
            if not sentence_words: continue

            freq_score = sum(frequency_map.get(w, 0) for w in sentence_words) / len(sentence_words)
            tfidf_score = sum(tfidf_map.get(w, 0) for w in sentence_words) / len(sentence_words)
            position_score = self._get_positional_multiplier(i, len(sents))
            
            # Sentence length regularization factor
            length_normalization = 0.4 if len(sentence.split()) < 6 else 1.0

            if mode == "Frequency Vector":
                final_score = freq_score * length_normalization
            elif mode == "TF-IDF Matrix":
                final_score = tfidf_score * length_normalization
            elif mode == "Positional Profile":
                final_score = position_score * length_normalization
            else:  # Combined Heuristics Engine
                final_score = (freq_score * 0.30) + (tfidf_score * 0.45) + (position_score * 0.25)

            ranked_matrix.append({
                "index": i,
                "sentence": sentence,
                "score": round(final_score, 4)
            })

        return sorted(ranked_matrix, key=lambda x: x["score"], reverse=True)


# ══════════════════════════════════════════════════════
# ⚡ SAFE AUTOMATED NEURAL ML ABSTRACTIVE PIPELINE
# ══════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def init_neural_pipeline_resources():
    """Instantiates underlying neural parameters cleanly bypassing the pipeline API bugs."""
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    
    # Utilizing ultra-optimized, high-throughput model to handle target architecture limitations
    model_checkpoint = "t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, legacy=False)
    neural_network = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)
    
    return tokenizer, neural_network


def compute_deep_abstractive_summary(corpus: str, length_tier: str) -> str:
    """Generates synthetic summaries using deterministic tensor map transformations."""
    if not corpus.strip() or len(corpus.split()) < 12:
        return "Insufficient text structure provided to initialize the neural transformation layers."

    try:
        # Load local cached instances safely without mutating variables
        tokenizer, model = init_neural_pipeline_resources()

        # Dynamic mapping of discrete tokens length limits
        if length_tier == "Compact Summary (Short)":
            max_tokens, min_tokens = 50, 20
        elif length_tier == "Balanced Insight (Medium)":
            max_tokens, min_tokens = 95, 45
        else:
            max_tokens, min_tokens = 170, 80

        # Prefix mandatory for T5 conditional attention distribution maps
        execution_tensor_inputs = tokenizer(
            "summarize: " + corpus,
            max_length=1024,
            truncation=True,
            return_tensors="pt"
        )

        output_beam_trajectories = model.generate(
            execution_tensor_inputs["input_ids"],
            num_beams=4,
            max_length=max_tokens,
            min_length=min_tokens,
            length_penalty=2.0,
            early_stopping=True
        )

        return tokenizer.decode(output_beam_trajectories[0], skip_special_tokens=True)

    except Exception as network_exception:
        return f"Neural Transformer Engine Exception: {str(network_exception)}"