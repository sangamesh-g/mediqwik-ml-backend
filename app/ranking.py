"""Experimental closed-set ranking policy."""

def ranking_order(probabilities):
    order = probabilities.argsort()[::-1]
    maximum = probabilities[order[0]]
    if maximum < .45 or maximum - probabilities[order[1]] < .10:
        return None
    return order

