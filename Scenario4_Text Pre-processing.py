# Scenario 4: Text Pre-processing
import pandas as pd
import re
import string
from typing import List, Union

def clean_text_column(df, column_name, 
                     remove_punctuation=True, 
                     remove_numbers=False,
                     remove_extra_whitespace=True):
    """
    Clean a text column in a DataFrame by converting to lowercase,
    removing special characters, and tokenizing.
    
    Args:
        df: pandas DataFrame containing the text data
        column_name: name of the column to clean
        remove_punctuation: whether to remove punctuation marks
        remove_numbers: whether to remove numbers
        remove_extra_whitespace: whether to remove extra whitespace
        
    Returns:
        pandas DataFrame with additional cleaned columns
    """
    # Create a copy to avoid modifying original data
    df_processed = df.copy()
    
    # Check if column exists
    if column_name not in df_processed.columns:
        raise ValueError(f"Column '{column_name}' not found in DataFrame")
    
    # Handle missing values by converting to empty string
    df_processed[column_name] = df_processed[column_name].fillna('')
    
    # Step 1: Convert to lowercase
    df_processed[f'{column_name}_lowercase'] = df_processed[column_name].str.lower()
    
    # Step 2: Remove special characters
    cleaned_text = df_processed[f'{column_name}_lowercase'].copy()
    
    if remove_punctuation:
        # Remove punctuation using string.punctuation
        cleaned_text = cleaned_text.apply(lambda x: x.translate(str.maketrans('', '', string.punctuation)))
    
    if remove_numbers:
        # Remove numbers
        cleaned_text = cleaned_text.apply(lambda x: re.sub(r'\d+', '', x))
    
    if remove_extra_whitespace:
        # Remove extra whitespace and strip
        cleaned_text = cleaned_text.apply(lambda x: re.sub(r'\s+', ' ', x).strip())
    
    df_processed[f'{column_name}_cleaned'] = cleaned_text
    
    # Step 3: Tokenize the text
    df_processed[f'{column_name}_tokens'] = df_processed[f'{column_name}_cleaned'].apply(
        lambda x: x.split() if x else []
    )
    
    return df_processed

def advanced_text_preprocessing(text: Union[str, List[str]], 
                              custom_stopwords: List[str] = None,
                              min_word_length: int = 2) -> List[str]:
    """
    Advanced text preprocessing function with additional options.
    
    Args:
        text: input text (string or list of strings)
        custom_stopwords: list of words to remove
        min_word_length: minimum length of words to keep
        
    Returns:
        List of cleaned tokens
    """
    if isinstance(text, list):
        text = ' '.join(text)
    
    if not isinstance(text, str):
        return []
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and punctuation
    text = re.sub(r'[^\w\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenize
    tokens = text.split()
    
    # Remove short words
    tokens = [token for token in tokens if len(token) >= min_word_length]
    
    # Remove custom stopwords if provided
    if custom_stopwords:
        custom_stopwords_lower = [word.lower() for word in custom_stopwords]
        tokens = [token for token in tokens if token not in custom_stopwords_lower]
    
    return tokens

# Create sample data for testing
print("Scenario 4 - Text Pre-processing:")
print("="*50)

# Sample dataset with various text examples
sample_texts = [
    "Hello World! This is a GREAT example.",
    "Check out @username on Twitter! #hashtag",
    "Email me at user@example.com for more info...",
    "Price: $29.99 (discount available!)",
    "Visit our website: https://www.example.com",
    "Special chars: !@#$%^&*()_+-={}[]|\\:;\"'<>,.?/",
    "Multiple    spaces   and\t\ttabs",
    "",  # Empty string
    None,  # None value
    "123 Numbers 456 in 789 text"
]

df_text = pd.DataFrame({
    'original_text': sample_texts,
    'id': range(len(sample_texts))
})

print("Original DataFrame:")
print(df_text)
print("\n" + "="*50)

# Test basic text cleaning
print("Basic Text Cleaning:")
print("-" * 30)
df_cleaned = clean_text_column(df_text, 'original_text')

# Display results
for i, row in df_cleaned.iterrows():
    print(f"Row {i}:")
    print(f"  Original: '{row['original_text']}'")
    print(f"  Lowercase: '{row['original_text_lowercase']}'")
    print(f"  Cleaned: '{row['original_text_cleaned']}'")
    print(f"  Tokens: {row['original_text_tokens']}")
    print()

# Test advanced preprocessing
print("Advanced Text Preprocessing:")
print("-" * 30)

# Define common stopwords
common_stopwords = ['a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 
                   'from', 'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 
                   'that', 'the', 'to', 'was', 'will', 'with', 'this', 'our']

# Apply advanced preprocessing
df_text['advanced_tokens'] = df_text['original_text'].apply(
    lambda x: advanced_text_preprocessing(x, custom_stopwords=common_stopwords, min_word_length=2)
    if pd.notna(x) else []
)

print("Advanced preprocessing results:")
for i, row in df_text.iterrows():
    if pd.notna(row['original_text']) and row['original_text']:
        print(f"Row {i}:")
        print(f"  Original: '{row['original_text']}'")
        print(f"  Advanced tokens: {row['advanced_tokens']}")
        print()

# Text analysis function
def analyze_text_data(df, text_column, tokens_column):
    """
    Analyze cleaned text data and provide statistics.
    """
    print("Text Analysis:")
    print("-" * 20)
    
    # Basic statistics
    total_texts = len(df)
    non_empty_texts = df[text_column].str.len().gt(0).sum()
    
    print(f"Total texts: {total_texts}")
    print(f"Non-empty texts: {non_empty_texts}")
    print(f"Empty texts: {total_texts - non_empty_texts}")
    
    # Token statistics
    all_tokens = []
    for tokens in df[tokens_column]:
        if isinstance(tokens, list):
            all_tokens.extend(tokens)
    
    print(f"Total tokens: {len(all_tokens)}")
    print(f"Unique tokens: {len(set(all_tokens))}")
    
    if all_tokens:
        avg_tokens_per_text = len(all_tokens) / non_empty_texts if non_empty_texts > 0 else 0
        print(f"Average tokens per text: {avg_tokens_per_text:.2f}")
        
        # Most common tokens
        from collections import Counter
        token_counts = Counter(all_tokens)
        print(f"Most common tokens: {token_counts.most_common(5)}")

# Analyze the processed data
print("\n" + "="*50)
analyze_text_data(df_cleaned, 'original_text_cleaned', 'original_text_tokens')