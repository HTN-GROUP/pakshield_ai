import re

def clean(text):
    text = str(text).lower().strip()
    text = re.sub(r'https?://\S+|www\.\S+|\b\w+\.(com|pk|net|org|ly)\S*', '<LINK>', text)
    text = re.sub(r'(\+?92|0)3\d{2}[- ]?\d{7}', '<PHONE>', text)
    text = re.sub(r'\b\d{8,}\b', '<ACCOUNT>', text)
    text = re.sub(r'\s+', ' ', text)
    return text