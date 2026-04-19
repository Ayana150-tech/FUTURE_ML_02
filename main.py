"""
main.py - Support Ticket Classifier
Dataset: IT Service Ticket Classification (Kaggle)
Columns: Document (text), Topic_group (category)
Run from project root: python main.py
Compatible with scikit-learn >=1.3.0
"""

import os
import pandas as pd
import numpy as np
import joblib
import re
import json
from datetime import datetime

# NLTK imports
import nltk
for res in ['stopwords', 'wordnet', 'omw-1.4']:
    try: nltk.data.find(f'corpora/{res}')
    except LookupError: nltk.download(res, quiet=True)
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# sklearn imports
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, 
    precision_score, recall_score, f1_score
)

# Plotting
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('seaborn-v0_8-whitegrid')

# ============================================================================
# 🔧 CONFIGURATION
# ============================================================================

# File paths
DATA_PATH = "data/tickets.csv"
MODEL_DIR = "models"
PLOT_DIR = "plots"

# Dataset column names (IT Service Ticket Dataset)
TEXT_COL = "Document"          # Raw ticket text
CATEGORY_COL = "Topic_group"   # Target category
PRIORITY_COL = "priority"      # We'll generate this

# Model settings
MAX_FEATURES = 3000
NGRAM_RANGE = (1, 2)
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Priority keyword rules (customize as needed)
PRIORITY_KEYWORDS = {
    "High": ["urgent", "down", "critical", "asap", "emergency", "blocked", 
             "cannot access", "error", "failed", "not working", "crash", "freeze"],
    "Medium": ["slow", "question", "help", "how to", "issue", "problem", 
               "delay", "waiting", "pending", "request"],
    "Low": ["info", "general", "update", "change", "add", "remove", "question about"]
}

# ============================================================================
# 🧹 TEXT PREPROCESSING
# ============================================================================

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def clean(self, text: str) -> str:
        """Clean one ticket text"""
        if not isinstance(text, str):
            return ""
        
        # Lowercase
        text = text.lower()
        
        # Remove URLs, emails, phone numbers
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', text)
        
        # Keep only letters & spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove stopwords + short words + lemmatize
        words = text.split()
        cleaned = [
            self.lemmatizer.lemmatize(w) 
            for w in words 
            if w not in self.stop_words and len(w) > 2
        ]
        
        return ' '.join(cleaned)


# ============================================================================
# 🎯 PRIORITY GENERATION (Rule-Based)
# ============================================================================

def generate_priority(text: str) -> str:
    """Generate priority label from ticket text using keyword rules"""
    if not isinstance(text, str):
        return "Medium"
    
    text_lower = text.lower()
    
    # Check High priority keywords first (most important)
    for kw in PRIORITY_KEYWORDS["High"]:
        if kw in text_lower:
            return "High"
    
    # Then Medium
    for kw in PRIORITY_KEYWORDS["Medium"]:
        if kw in text_lower:
            return "Medium"
    
    # Default to Low
    return "Low"


# ============================================================================
# 🤖 MODEL TRAINING (FIXED for scikit-learn >=1.5)
# ============================================================================

def train_classifier(texts, labels, model_name):
    """Train TF-IDF + Logistic Regression classifier"""
    
    print(f"🔄 Training {model_name} classifier...")
    
    # 1. Vectorize text
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=NGRAM_RANGE,
        min_df=2,
        max_df=0.9,
        sublinear_tf=True
    )
    X = vectorizer.fit_transform(texts)
    
    # 2. Encode labels
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    
    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    # 4. Train model (✅ FIXED: removed multi_class parameter for sklearn >=1.5)
    model = LogisticRegression(
        max_iter=1000,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        solver='lbfgs'
    )
    model.fit(X_train, y_train)
    
    # 5. Evaluate
    y_pred = model.predict(X_test)
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'y_test': y_test,
        'y_pred': y_pred,
        'classes': encoder.classes_
    }
    
    # 6. Save artifacts
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODEL_DIR, f"{model_name}_model.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, f"{model_name}_vectorizer.pkl"))
    joblib.dump(encoder, os.path.join(MODEL_DIR, f"{model_name}_encoder.pkl"))
    
    print(f"✅ {model_name} model saved | Accuracy: {metrics['accuracy']:.2%}")
    
    return model, vectorizer, encoder, metrics


# ============================================================================
# 📊 EVALUATION & PLOTTING
# ============================================================================

def evaluate_and_plot(metrics, model_name):
    """Print metrics and save confusion matrix"""
    
    print(f"\n📊 {model_name.upper()} CLASSIFICATION REPORT")
    print("=" * 60)
    print(f"Accuracy:  {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall:    {metrics['recall']:.2%}")
    print(f"F1-Score:  {metrics['f1']:.2%}")
    
    # Detailed report
    print(f"\n📋 Detailed Report:")
    print(classification_report(
        metrics['y_test'], 
        metrics['y_pred'], 
        target_names=metrics['classes'],
        zero_division=0
    ))
    
    # Confusion Matrix
    os.makedirs(PLOT_DIR, exist_ok=True)
    cm = confusion_matrix(metrics['y_test'], metrics['y_pred'])
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=metrics['classes'], 
                yticklabels=metrics['classes'],
                cbar_kws={'label': 'Count'})
    plt.title(f'Confusion Matrix - {model_name.capitalize()}', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=11)
    plt.ylabel('True Label', fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    plot_path = os.path.join(PLOT_DIR, f"confusion_{model_name}.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📈 Confusion matrix saved to: {plot_path}")


# ============================================================================
# 🔮 PREDICTION CLASS
# ============================================================================

class TicketPredictor:
    """Load models and make predictions on new tickets"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        
        # Load Category Model
        self.cat_model = joblib.load(os.path.join(MODEL_DIR, "category_model.pkl"))
        self.cat_vectorizer = joblib.load(os.path.join(MODEL_DIR, "category_vectorizer.pkl"))
        self.cat_encoder = joblib.load(os.path.join(MODEL_DIR, "category_encoder.pkl"))
        
        # Load Priority Model
        self.pri_model = joblib.load(os.path.join(MODEL_DIR, "priority_model.pkl"))
        self.pri_vectorizer = joblib.load(os.path.join(MODEL_DIR, "priority_vectorizer.pkl"))
        self.pri_encoder = joblib.load(os.path.join(MODEL_DIR, "priority_encoder.pkl"))
    
    def predict_category(self, text: str) -> dict:
        """Predict ticket category"""
        cleaned = self.preprocessor.clean(text)
        features = self.cat_vectorizer.transform([cleaned])
        
        pred_idx = self.cat_model.predict(features)[0]
        proba = self.cat_model.predict_proba(features)[0]
        
        return {
            "category": self.cat_encoder.inverse_transform([pred_idx])[0],
            "confidence": float(max(proba)),
            "all_scores": dict(zip(
                self.cat_encoder.classes_,
                [round(float(p), 3) for p in proba]
            ))
        }
    
    def predict_priority(self, text: str) -> dict:
        """Predict priority level"""
        cleaned = self.preprocessor.clean(text)
        features = self.pri_vectorizer.transform([cleaned])
        
        pred_idx = self.pri_model.predict(features)[0]
        proba = self.pri_model.predict_proba(features)[0]
        
        return {
            "priority": self.pri_encoder.inverse_transform([pred_idx])[0],
            "confidence": float(max(proba)),
            "method": "ml_model"
        }
    
    def predict(self, text: str) -> dict:
        """Full prediction: category + priority"""
        cat_result = self.predict_category(text)
        pri_result = self.predict_priority(text)
        
        return {
            "input_text": text[:100] + "..." if len(text) > 100 else text,
            "category": cat_result,
            "priority": pri_result,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }


# ============================================================================
# 🚀 MAIN PIPELINE
# ============================================================================

def main():
    """Run the complete support ticket classification pipeline"""
    
    print("🎫 SUPPORT TICKET CLASSIFIER")
    print("Dataset: IT Service Ticket Classification (Kaggle)")
    print("=" * 60)
    print(f"⏰ Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # ------------------------------------------------------------------------
    # 1️⃣ LOAD DATA
    # ------------------------------------------------------------------------
    print("📥 Loading dataset...")
    
    if not os.path.exists(DATA_PATH):
        print(f"❌ Error: {DATA_PATH} not found!")
        print("💡 Download from: https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset")
        print("💡 Save as: data/tickets.csv")
        return
    
    df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')  # Handle UTF-8-BOM encoding
    print(f"✅ Loaded {len(df):,} tickets")
    print(f"📋 Columns: {list(df.columns)}")
    
    # Verify required columns
    if TEXT_COL not in df.columns or CATEGORY_COL not in df.columns:
        print(f"❌ Error: Expected columns '{TEXT_COL}' and '{CATEGORY_COL}' not found!")
        print(f"💡 Actual columns: {list(df.columns)}")
        return
    
    # Drop missing values
    df = df.dropna(subset=[TEXT_COL, CATEGORY_COL]).reset_index(drop=True)
    print(f"✅ After cleaning: {len(df):,} tickets\n")
    
    # ------------------------------------------------------------------------
    # 2️⃣ GENERATE PRIORITY LABELS
    # ------------------------------------------------------------------------
    print("🔥 Generating priority labels (rule-based)...")
    df[PRIORITY_COL] = df[TEXT_COL].apply(generate_priority)
    print(f"📊 Priority distribution: {df[PRIORITY_COL].value_counts().to_dict()}\n")
    
    # ------------------------------------------------------------------------
    # 3️⃣ TEXT PREPROCESSING
    # ------------------------------------------------------------------------
    print("🧹 Preprocessing text...")
    preprocessor = TextPreprocessor()
    df['cleaned_text'] = df[TEXT_COL].apply(preprocessor.clean)
    
    # Show example
    if len(df) > 0:
        print(f"\n🔍 Before: {df[TEXT_COL].iloc[0][:100]}")
        print(f"✨ After:  {df['cleaned_text'].iloc[0][:100]}\n")
    
    # ------------------------------------------------------------------------
    # 4️⃣ TRAIN CATEGORY CLASSIFIER
    # ------------------------------------------------------------------------
    cat_model, cat_vec, cat_enc, cat_metrics = train_classifier(
        texts=df['cleaned_text'].tolist(),
        labels=df[CATEGORY_COL].tolist(),
        model_name="category"
    )
    evaluate_and_plot(cat_metrics, "category")
    
    # ------------------------------------------------------------------------
    # 5️⃣ TRAIN PRIORITY CLASSIFIER
    # ------------------------------------------------------------------------
    pri_model, pri_vec, pri_enc, pri_metrics = train_classifier(
        texts=df['cleaned_text'].tolist(),
        labels=df[PRIORITY_COL].tolist(),
        model_name="priority"
    )
    evaluate_and_plot(pri_metrics, "priority")
    
    # ------------------------------------------------------------------------
    # 6️⃣ LIVE PREDICTION DEMO
    # ------------------------------------------------------------------------
    print(f"\n🎯 LIVE PREDICTION DEMO")
    print("=" * 60)
    
    predictor = TicketPredictor()
    
    # Test tickets representative of IT support
    test_tickets = [
        "Cannot access shared drive after password reset - urgent!",
        "How do I request a new software license for my team?",
        "Printer not connecting to network, need help ASAP",
        "System is completely down, customers cannot checkout - CRITICAL",
        "What is the process for updating my employee profile?",
        "Getting error 404 when trying to access HR portal"
    ]
    
    for i, ticket in enumerate(test_tickets, 1):
        result = predictor.predict(ticket)
        print(f"\n{i}. 📝 {result['input_text']}")
        print(f"   🏷️  Category: {result['category']['category']} ({result['category']['confidence']:.1%})")
        print(f"   🔥 Priority: {result['priority']['priority']} ({result['priority']['confidence']:.1%}) [{result['priority']['method']}]")
    
    # ------------------------------------------------------------------------
    # 7️⃣ SAVE SUMMARY REPORT
    # ------------------------------------------------------------------------
    report = {
        "dataset": "IT Service Ticket Classification (Kaggle)",
        "total_tickets": len(df),
        "categories": df[CATEGORY_COL].nunique(),
        "category_accuracy": cat_metrics['accuracy'],
        "category_f1": cat_metrics['f1'],
        "priority_accuracy": pri_metrics['accuracy'],
        "priority_f1": pri_metrics['f1'],
        "models_saved": [f for f in os.listdir(MODEL_DIR) if f.endswith('.pkl')],
        "plots_saved": [f for f in os.listdir(PLOT_DIR) if f.endswith('.png')],
        "timestamp": datetime.now().isoformat()
    }
    
    report_path = os.path.join(MODEL_DIR, "training_report.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    # ------------------------------------------------------------------------
    # ✅ COMPLETION
    # ------------------------------------------------------------------------
    print(f"\n{'=' * 60}")
    print("✅ PIPELINE COMPLETE!")
    print(f"📁 Models saved to: {MODEL_DIR}/")
    print(f"📈 Plots saved to: {PLOT_DIR}/")
    print(f"📄 Report saved to: {report_path}")
    print(f"⏰ Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n💡 Next steps:")
    print("   • Review plots in /plots folder")
    print("   • Test your own tickets in the predictor")
    print("   • Push to GitHub for submission!")
    print("=" * 60)


# ============================================================================
# 🏁 ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()