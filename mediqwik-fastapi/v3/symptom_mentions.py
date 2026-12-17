"""Recognize current, first-person mentions of label-directory symptoms."""
import re

import numpy as np

from shared.paths import ARTIFACTS
from v2.symptom_labels import ALIASES


# Alternate surface forms for existing indications. A symptom term never
# supplies a diagnosis or adds an indication to the product directory.
SURFACE_FORMS = {
    'running a temperature': 'fever',
    'elevated temperature': 'fever',
    'temperature is up': 'fever',
    'head hurts': 'headache',
    'headaches': 'headache',
    'aching back': 'backache',
    'sore muscles': 'body aches',
    'period cramps': 'menstrual cramps',
    'bringing up mucus': 'cough with mucus',
    'coughing up mucus': 'cough with mucus',
}


class SymptomMentions:
    def __init__(self, encoder, supported_symptoms):
        self.encoder = encoder
        self.terms = {term: term for term in supported_symptoms}
        self.terms.update({term: canonical for term, canonical in (ALIASES | SURFACE_FORMS).items()
                           if canonical in self.terms})
        alternatives = '|'.join(map(re.escape, sorted(self.terms, key=len, reverse=True)))
        self.pattern = re.compile(rf'(?<!\w)(?:{alternatives})(?!\w)', re.IGNORECASE)
        with np.load(ARTIFACTS / 'v3_symptom_mentions.npz', allow_pickle=False) as model:
            self.weights = model['embedding_weights']
            self.context_weights = dict(zip(model['context_terms'].tolist(),
                                            model['context_weights'].tolist(), strict=True))
            self.bias = float(model['bias'].item())
            self.threshold = float(model['threshold'].item())

    def find(self, description):
        description = ' '.join(description.casefold().split())
        matches = list(self.pattern.finditer(description))
        if not matches or len(matches) > 16:
            return []
        # Center the context on the mention so it remains inside the encoder's
        # token window even when the input begins with an unrelated narrative.
        inputs = [
            self.mark(description[max(0, match.start() - 200):match.start()],
                      description[match.end():match.end() + 200], match.group())
            for match in matches
        ]
        scores = self.encoder.embed(inputs) @ self.weights + self.bias
        scores += [sum(self.context_weights.get(feature, 0.0) for feature in context_features(text))
                   for text in inputs]
        accepted = (self.terms[match.group()] for match, score in zip(matches, scores, strict=True)
                    if score >= self.threshold)
        return list(dict.fromkeys(accepted))

    @staticmethod
    def mark(before, after, term):
        # Keeping the actual term lets the model distinguish, for example,
        # common-cold mentions from descriptions of feeling cold.
        brackets = str.maketrans('[]', '  ')
        before, after = before.translate(brackets), after.translate(brackets)
        return f'{before} [ {term} ] {after}'


def context_features(text):
    """Mark word order and the side of the selected mention for the fit."""
    before, marked = text.rsplit(' [ ', 1)
    _, after = marked.split(' ] ', 1)
    left = re.findall(r"[a-z]+(?:'[a-z]+)?", before)
    right = re.findall(r"[a-z]+(?:'[a-z]+)?", after)
    features = set()
    for side, words in (('left', left), ('right', right), ('all', left + ['<mention>'] + right)):
        for size in (1, 2, 3):
            features.update(f'{side}:' + ' '.join(words[i:i + size])
                            for i in range(len(words) - size + 1))
    features.update(f'before-{size}:' + ' '.join(left[-size:]) for size in (1, 2, 3))
    features.update(f'after-{size}:' + ' '.join(right[:size]) for size in (1, 2, 3))
    return features
