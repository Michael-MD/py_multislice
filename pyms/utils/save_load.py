import pickle

def save_result(result, filename):
    """
    Save the result to a file using pickle.
    
    Parameters:
    result (any): The result to be saved.
    filename (str): The name of the file to save the result to.
    """
    with open(filename, 'wb') as file:
        pickle.dump(result, file)
    print(f"Result saved to {filename}")

def load_result(filename):
    """
    Load the result from a file using pickle.
    
    Parameters:
    filename (str): The name of the file to load the result from.
        Returns:
    any: The loaded result.
    """
    with open(filename, 'rb') as file:
        result = pickle.load(file)
    print(f"Result loaded from {filename}")
    return result
