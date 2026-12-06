from collections import Counter
def random_forest_vote(predictions: list) -> list:
    """
    Returns the majority-vote label for every sample.
    """
    # Write code here
    # we have to iterate coloumnwise
    ans=[]
    for preds in zip(*predictions):
        freq=Counter(preds)
        freq=sorted(freq.items(),key=lambda x:(-x[1],x[0]))
        print(freq[0][0])
        ans.append(freq[0][0])
    return ans