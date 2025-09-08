# Scenario 10: Summarization with Constraints
import re

def summarize_with_constraints(article_text: str, max_sentences: int = 2, max_words: int = 50) -> str:
    """
    Summarize news article with sentence and word constraints.
    
    Args:
        article_text: The article text to summarize
        max_sentences: Maximum number of sentences (default: 2)
        max_words: Maximum number of words (default: 50)
    
    Returns:
        Constrained summary
    """
    # Simple extractive summarization (take first sentences as summary)
    # In practice, you might use a more sophisticated summarization model
    
    sentences = re.split(r'[.!?]+', article_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # Take first max_sentences sentences as summary
    summary_sentences = sentences[:max_sentences]
    summary = '. '.join(summary_sentences)
    
    # Add period if doesn't end with punctuation
    if summary and not summary.endswith('.'):
        summary += '.'
    
    # Check word count and truncate if necessary
    words = summary.split()
    if len(words) > max_words:
        # Find the last complete sentence within word limit
        truncated_summary = ""
        word_count = 0
        
        for sentence in summary_sentences:
            sentence_words = sentence.split()
            if word_count + len(sentence_words) <= max_words:
                if truncated_summary:
                    truncated_summary += ". " + sentence
                else:
                    truncated_summary = sentence
                word_count += len(sentence_words)
            else:
                break
        
        # Ensure it ends with a period
        if truncated_summary and not truncated_summary.endswith('.'):
            truncated_summary += '.'
            
        return truncated_summary if truncated_summary else summary[:max_words] + "..."
    
    return summary

# Advanced version using a prompt-based approach (mock implementation)
def create_summarization_prompt(article_text: str) -> str:
    """
    Create a prompt for AI-based summarization with constraints.
    
    Args:
        article_text: Article to summarize
    
    Returns:
        Formatted prompt for summarization
    """
    prompt = f"""
    Please summarize the following news article in exactly 2 sentences.
    The summary should be concise, informative, and capture the main points.
    If the summary would exceed 50 words, prioritize the most important information
    and ensure it ends with a complete sentence.
    
    Article:
    {article_text}
    
    Summary (2 sentences, ≤50 words):
    """
    return prompt

def process_ai_summary(summary: str, max_words: int = 50) -> str:
    """
    Process AI-generated summary to ensure it meets constraints.
    
    Args:
        summary: AI-generated summary
        max_words: Maximum word limit
    
    Returns:
        Processed summary meeting constraints
    """
    # Clean up the summary
    summary = summary.strip()
    
    # Split into sentences
    sentences = re.split(r'[.!?]+', summary)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # Reconstruct with proper punctuation
    result = ""
    word_count = 0
    
    for i, sentence in enumerate(sentences):
        sentence_words = len(sentence.split())
        if word_count + sentence_words <= max_words:
            if result:
                result += ". " + sentence
            else:
                result = sentence
            word_count += sentence_words
        else:
            break
    
    # Ensure proper ending
    if result and not result.endswith('.'):
        result += '.'
    
    return result

# Example usage
article = """
Scientists have discovered a new species of butterfly in the Amazon rainforest. 
The butterfly, named Morpho amazonicus, has distinctive blue and gold wings that 
span up to 6 inches. Researchers believe this species has been isolated in a 
small region of the forest for thousands of years. The discovery highlights 
the incredible biodiversity of the Amazon and the importance of conservation 
efforts to protect these unique ecosystems from deforestation and climate change.
"""

summary = summarize_with_constraints(article)
print(f"Summary: {summary}")
print(f"Word count: {len(summary.split())}")

# Example with prompt creation
prompt = create_summarization_prompt(article)
print(f"\nSummarization prompt:\n{prompt}")