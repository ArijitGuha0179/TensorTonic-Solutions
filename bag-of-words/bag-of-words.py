import numpy as np
from collections import Counter

def bag_of_words_vector(tokens: list, vocab: list) -> np.ndarray:
    """
    Returns a NumPy array with length len(vocab).
    """
    # Write code here
    freq=Counter(tokens)
    ans=[]
    for x in vocab:
        ans.append(freq[x])

    return ans