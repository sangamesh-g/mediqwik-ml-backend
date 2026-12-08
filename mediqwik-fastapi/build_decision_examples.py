"""Build synthetic decision examples. Labels describe evidence, not health status."""
from itertools import product
import json
from pathlib import Path

FAMILIES = {
    'possible_everyday_response': [
        ('sleep after a meal', ['sleepiness after a large lunch', 'a brief afternoon slump after a meal', 'feeling drowsy after eating a heavy meal']),
        ('exertion', ['tiredness shortly after a workout', 'getting winded after a long run and then recovering', 'fatigue immediately after lifting weights']),
        ('delayed soreness', ['mild muscle soreness the day after weight training', 'sore thighs after my first gym session', 'aching calves the day after a long hike']),
        ('sleep loss', ['tiredness after a night of very little sleep', 'feeling sleepy after staying up late', 'low energy after missing sleep']),
        ('visual effort', ['mild head discomfort after a long day at the computer', 'tired eyes after reading for hours', 'eyes feeling strained after working at a screen', 'a mild headache after working all day', 'a dull headache after a long work shift', 'a light headache and tired eyes at the end of a workday']),
        ('position', ['brief stiffness after sitting for hours that eases when I move', 'a foot briefly tingles after sitting on it', 'neck stiffness after holding one position for a long time']),
    ],
    'insufficient_specificity': [
        ('temperature', ['fever', 'a high temperature', 'feeling feverish', 'fever and cold symptoms']),
        ('head pain', ['headache', 'my head hurts', 'pain in my head']),
        ('low energy', ['fatigue', 'low energy', 'I feel tired']),
        ('dizziness', ['dizziness', 'feeling dizzy', 'lightheadedness']),
        ('belly', ['stomach pain', 'belly ache', 'abdominal discomfort']),
        ('skin', ['a skin rash', 'itching', 'a patch of irritated skin']),
        ('generic', ['aches', 'feeling unwell', 'discomfort']),
    ],
    'consider_condition_candidates': [
        ('nasal cluster', ['sneezing and runny nose', 'sneezing, runny nose and scratchy throat', 'a blocked nose and repeated sneezing with watery eyes']),
        ('glucose cluster', ['frequent urination and excessive thirst', 'increased thirst, peeing often and losing weight without trying', 'excessive hunger and thirst with frequent urination']),
        ('urinary cluster', ['burning and pain with urination plus a frequent urge', 'stinging when I pee with frequent toilet trips', 'pain on urination and blood in the urine']),
        ('neurologic cluster', ['repeated headaches on one side with nausea and sensitivity to light', 'head pain with nausea and light sensitivity', 'throbbing pain on one side of my head with light bothering me']),
        ('digestive cluster', ['burning behind my chest after eating and sour liquid coming up', 'acid taste with burning after lying down after a meal', 'a sour taste and burning in my throat after meals']),
        ('respiratory cluster', ['wheezing with a tight chest and shortness of breath', 'repeated wheezing and breathlessness', 'shortness of breath along with wheezing and chest tightness']),
        ('bowel cluster', ['hard stools, straining and fewer bowel movements', 'difficulty passing hard stools and going much less often', 'infrequent bowel movements with hard stool']),
        ('ear cluster', ['ear pain with fluid leaking and reduced hearing', 'earache with a discharge and muffled hearing', 'pain inside my ear with drainage']),
    ],
    'escalate_review': [
        ('breathing distress', ['chest pain and difficulty breathing', 'crushing pressure in my chest and I cannot catch my breath', 'trouble breathing with severe chest pain']),
        ('stroke-like cluster', ['sudden facial droop and difficulty speaking', 'one side of my face suddenly dropped and my speech is slurred', 'sudden one-sided weakness and trouble talking']),
        ('severe reaction', ['my throat is swelling and I am struggling to breathe', 'swollen tongue with difficulty breathing', 'my lips and throat are swelling and I cannot get enough air']),
        ('loss of consciousness', ['they collapsed and will not wake up', 'the person is unconscious and unresponsive', 'someone passed out and is not responding']),
        ('bleeding distress', ['heavy bleeding that will not stop and I feel faint', 'losing a lot of blood and nearly passing out', 'severe ongoing bleeding and becoming very weak']),
    ],
}

FRAMES = [
    '{}', 'My main concern is {}', 'I want to ask about {}',
    'Can you help me understand {}?', 'The issue I noticed is {}',
    'I am contacting you about {}', 'What might explain {}?',
    'I wanted to check about {}', 'I would like some help with {}',
    'The symptom I want to describe is {}', 'I have a question about {}',
    'I am trying to understand {}', 'Please help me make sense of {}',
    'I need guidance on {}', 'I am reaching out about {}',
]
ENDINGS = ['', '.', ' today.', ' Can you help?', ' What information would you need?']


def examples():
    for label, families in FAMILIES.items():
        for group, phrases in families:
            for phrase, frame, ending in product(phrases, FRAMES, ENDINGS):
                yield {'text': frame.format(phrase).rstrip('?.') + ending,
                       'label': label, 'group': group}


if __name__ == '__main__':
    rows = {row['text']: row for row in examples()}
    path = Path(__file__).with_name('data') / 'decision_examples.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows.values()), encoding='utf-8')
    print(len(rows), 'synthetic examples')
