# Scenario 9: Structured Response Generation with Gemini API
import json
import re
from typing import Dict, Any, Optional

# Note: This is a mock implementation since we don't have actual Gemini API access
class MockGeminiAPI:
    """Mock Gemini API for demonstration purposes"""
    
    def generate_content(self, prompt: str) -> str:
        # Mock response - in reality this would call the actual API
        return '''
        {
            "benefits": [
                "Rich ecosystem of data science libraries like pandas, numpy, and scikit-learn",
                "Simple and readable syntax that makes data analysis code easy to understand",
                "Strong community support and extensive documentation for data science workflows"
            ]
        }
        '''

def generate_structured_response(query: str, api_client=None) -> Dict[str, Any]:
    """
    Generate structured JSON response using Gemini API with error handling.
    
    Args:
        query: The query to send to the API
        api_client: Gemini API client instance
    
    Returns:
        Dictionary containing the structured response or error info
    """
    if api_client is None:
        api_client = MockGeminiAPI()
    
    # Create structured prompt
    prompt = f"""
    Please respond to the following query in valid JSON format:
    Query: {query}
    
    Response format should be JSON with appropriate structure.
    Ensure the response is valid JSON that can be parsed.
    """
    
    try:
        # Get response from API
        response = api_client.generate_content(prompt)
        
        # Extract JSON from response (handle cases where response has extra text)
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            json_str = json_match.group()
        else:
            json_str = response.strip()
        
        # Parse JSON
        parsed_response = json.loads(json_str)
        
        return {
            "success": True,
            "data": parsed_response,
            "raw_response": response
        }
        
    except json.JSONDecodeError as e:
        return {
            "success": False,
            "error": f"Invalid JSON response: {str(e)}",
            "raw_response": response if 'response' in locals() else None,
            "fallback_data": {"error": "Could not parse structured response"}
        }
    
    except Exception as e:
        return {
            "success": False,
            "error": f"API error: {str(e)}",
            "fallback_data": {"error": "API request failed"}
        }

# Example usage
query = "List 3 benefits of Python for data science."
result = generate_structured_response(query)
print(f"Success: {result['success']}")
if result['success']:
    print(f"Benefits: {result['data'].get('benefits', [])}")
else:
    print(f"Error: {result['error']}")