import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Suspicious TLDs commonly used in phishing
SUSPICIOUS_TLDS = [".xyz", ".top", ".click", ".work", ".biz", ".online", ".site", ".info", ".club", ".icu", ".download"]
# Common URL shortener services
URL_SHORTENERS = ["bit.ly", "tinyurl.com", "goo.gl", "ow.ly", "t.co", "is.gd", "buff.ly", "adf.ly"]
# Urgency & Phishing Keywords
URGENCY_KEYWORDS = [
    "urgent", "immediately", "action required", "account suspended", "verify", 
    "unauthorized", "password", "security alert", "bank", "invoice", "claim", 
    "tax refund", "locked", "billing update", "payroll", "reward", "quota"
]

def extract_structural_features_from_dict(row):
    """
    Extracts structural and URL numerical features from an email entry.
    Accepts a dictionary or pandas Series with keys: 'subject', 'body', 'urls'.
    """
    subject = str(row.get('subject', ''))
    body = str(row.get('body', ''))
    urls = str(row.get('urls', ''))
    full_text = f"{subject} {body} {urls}"
    
    # 1. URL Count
    url_pattern = r'https?://[^\s]+'
    found_urls = re.findall(url_pattern, full_text)
    url_count = len(found_urls)
    
    # 2. IP Address in URL Detection
    ip_pattern = r'https?://(?:\d{1,3}\.){3}\d{1,3}'
    has_ip = 1 if re.search(ip_pattern, full_text) else 0
    
    # 3. Shortener Detection
    has_shortener = 1 if any(short in full_text.lower() for short in URL_SHORTENERS) else 0
    
    # 4. Suspicious TLD Detection
    has_suspicious_tld = 1 if any(tld in full_text.lower() for tld in SUSPICIOUS_TLDS) else 0
    
    # 5. Urgency Keyword Count
    lower_text = full_text.lower()
    urgency_count = sum(lower_text.count(word) for word in URGENCY_KEYWORDS)
    
    # 6. CAPS Ratio
    words = full_text.split()
    caps_count = sum(1 for w in words if w.isupper() and len(w) > 1)
    caps_ratio = caps_count / (len(words) + 1e-5)
    
    # 7. Exclamation Count
    exclamation_count = full_text.count('!')
    
    # 8. HTTPS present in URLs vs HTTP only
    has_https = 1 if "https://" in lower_text else 0
    
    return [
        url_count,
        has_ip,
        has_shortener,
        has_suspicious_tld,
        urgency_count,
        caps_ratio,
        exclamation_count,
        has_https
    ]


class StructuralFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer for email URL and structural features."""
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            features = X.apply(extract_structural_features_from_dict, axis=1).tolist()
        elif isinstance(X, list):
            features = [extract_structural_features_from_dict(item) for item in X]
        else:
            features = [extract_structural_features_from_dict({'subject': str(X), 'body': '', 'urls': ''})]
        return np.array(features)


class TextCombiner(BaseEstimator, TransformerMixin):
    """Combines subject, body, and urls columns into a single string for TF-IDF."""
    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            return (X['subject'].fillna('') + ' ' + X['body'].fillna('') + ' ' + X['urls'].fillna('')).tolist()
        elif isinstance(X, list):
            return [f"{item.get('subject', '')} {item.get('body', '')} {item.get('urls', '')}" for item in X]
        return [str(X)]


def build_preprocessor():
    """
    Builds a Scikit-learn ColumnTransformer combining text TF-IDF features 
    with engineered numeric structural/URL features.
    """
    text_pipeline = Pipeline([
        ('combiner', TextCombiner()),
        ('tfidf', TfidfVectorizer(max_features=2500, ngram_range=(1, 2), stop_words='english', sublinear_tf=True))
    ])

    struct_pipeline = Pipeline([
        ('extractor', StructuralFeatureExtractor()),
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('text', text_pipeline, ['subject', 'body', 'urls']),
            ('struct', struct_pipeline, ['subject', 'body', 'urls'])
        ]
    )
    return preprocessor

if __name__ == "__main__":
    test_sample = pd.DataFrame([{
        'subject': 'URGENT: Verify Account Now!',
        'body': 'Your bank account has been suspended. Click here to verify: http://192.168.1.1/login',
        'urls': 'http://192.168.1.1/login'
    }])
    feats = extract_structural_features_from_dict(test_sample.iloc[0])
    print("Extracted Test Structural Features:", feats)
