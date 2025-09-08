# Scenario 1: Data Validation
def validate_data(data):
    """
    Checks if a list of dictionaries contains valid integer values for the "age" key.
    Returns a list of invalid entries.
    
    Args:
        data: List of dictionaries containing user data
        
    Returns:
        List of dictionaries that have invalid age values
    """
    invalid_entries = []
    
    for entry in data:
        # Check if 'age' key exists
        if 'age' not in entry:
            invalid_entries.append(entry)
            continue
            
        age = entry['age']
        
        # Check if age is an integer or can be converted to integer
        try:
            # If it's already an int, it's valid
            if isinstance(age, int):
                continue
            # If it's a string that represents an integer, it's invalid per requirements
            elif isinstance(age, str):
                # Even if string can be converted to int, it's still invalid format
                invalid_entries.append(entry)
            else:
                # Any other type is invalid
                invalid_entries.append(entry)
        except (ValueError, TypeError):
            invalid_entries.append(entry)
    
    return invalid_entries

# Test the function
test_data = [
    {"name": "Alice", "age": 30},
    {"name": "Bob", "age": "25"},  # Invalid - string
    {"name": "Charlie", "age": 35},
    {"name": "David", "age": 28.5},  # Invalid - float
    {"name": "Eve"},  # Invalid - missing age
    {"name": "Frank", "age": None},  # Invalid - None
]

print("Scenario 1 - Data Validation:")
invalid_data = validate_data(test_data)
print(f"Invalid entries: {invalid_data}")
print()