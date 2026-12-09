"""Create deterministic synthetic examples for medication-necessity research."""
from itertools import product
import json
from pathlib import Path
import random

GROUPS = {
    'no_medication': [
        ('short_lived', ['Brief discomfort has gone away on its own', 'I feel fine now after a transient discomfort']),
        ('exercise_recovery', ['My usual exercise tiredness resolved after taking a break', 'I feel back to normal after resting from my regular workout']),
        ('no_symptoms', ['I have no current symptoms and feel like usual', 'I feel well and wondered whether I need a medicine just in case']),
        ('meal_sleepiness', ['I felt briefly sleepy after lunch and it passed', 'I tend to get drowsy right after a large meal and recover']),
        ('routine_question', ['I have no complaints and want general information', 'Just a healthy routine check-in without any symptoms']),
    ],
    'self_care': [
        ('mild_cold', ['Runny nose and a slight scratchy throat, already getting better', 'Mild cold symptoms and I can eat and drink as usual']),
        ('mild_cough', ['An occasional mild cough after a cold that is improving', 'I have a light cough, otherwise I am comfortable']),
        ('muscle_recovery', ['My leg muscles feel mildly sore after training and are loosening up', 'Mild workout soreness the next morning and I am moving normally']),
        ('throat_irritation', ['My throat is a little dry from talking all afternoon', 'A mildly scratchy throat after talking for hours, better with water']),
        ('sleep_loss', ['I am tired after one short night and feel well otherwise', 'I lost sleep on a trip and am a little tired today']),
    ],
    'insufficient_information': [
        ('vague_fever', ['I have fever', 'Feeling hot and want tablets']),
        ('vague_pain', ['I hurt', 'Pain and I need something']),
        ('vague_belly', ['Something is wrong with my stomach', 'My belly feels off']),
        ('vague_unwell', ['I am unwell, which medicine', 'I do not feel like myself']),
        ('unknown_symptoms', ['Which tablets should I take for this', 'I need medicine but I have not described my symptoms']),
    ],
    'minor_illness_otc_review': [
        ('headache', ['I have an occasional mild headache this afternoon and am looking for temporary pain relief', 'I have a mild headache like my usual headaches and would like short-term relief']),
        ('backache', ['My mild backache started after gardening today and I want temporary pain relief', 'I would like temporary relief of my minor backache after housework']),
        ('muscle_pain', ['My muscles are mildly aching today and I would like temporary relief', 'I want to look up a label for temporary relief of minor muscular aches']),
        ('menstrual_aches', ['I have my usual mild menstrual cramps today and am looking for temporary pain relief', 'Mild period cramps similar to previous months and I am looking for short term relief']),
        ('minor_cold_aches', ['I have mild aches with a cold today and want temporary relief for the aches', 'I want to look up a pain relief label for minor aches alongside mild cold symptoms']),
    ],
    'contraindication_review': [
        ('allergy', ['I developed hives after taking the same pain reliever last time', 'I am allergic to acetaminophen and want to take a product containing it']),
        ('pregnancy', ['I am pregnant and do not know whether I can take this medicine', 'I am breastfeeding and would like to check a medicine before using it']),
        ('interaction', ['I take warfarin and want to add an extra strength pain reliever', 'I already took a combination cold product and do not know if this would duplicate an ingredient']),
        ('liver_history', ['I have liver disease and want to use an acetaminophen product', 'I have cirrhosis and have a question about an extra strength pain reliever']),
        ('unknown_medication', ['I take several prescription medicines and do not know their names', 'I am taking a daily medicine but I do not know what it is']),
    ],
    'prescription_review': [
        ('antibiotic_request', ['I want to start a prescription antibiotic left over from a previous illness', 'Can I start antibiotics without having this infection checked']),
        ('refill', ['I ran out of my prescribed medication and need a refill', 'I want to get a repeat prescription without contacting the prescriber']),
        ('insulin', ['I am considering changing my prescribed insulin schedule', 'I have a question about changing my insulin prescription']),
        ('steroid', ['I want to start a course of prescription steroids', 'I want to use leftover steroid tablets for a new problem']),
        ('ongoing_unexplained', ['I have had persistent symptoms for weeks and want to start a prescription medicine', 'I would like a prescription for a new condition that has not been evaluated']),
    ],
    'emergency_review': [
        ('breathing', ['I suddenly cannot breathe and my face is turning blue', 'I have severe trouble breathing and cannot finish a sentence']),
        ('chest', ['My chest feels crushed and I am gasping for air', 'I suddenly have severe chest pressure and difficulty breathing']),
        ('neuro', ['One side of my face fell and I cannot speak clearly', 'I suddenly cannot move one arm and my words are slurred']),
        ('overdose', ['I accidentally took much more medicine than the label directs', 'A child swallowed several unknown tablets from a bottle']),
        ('unresponsive', ['I cannot wake the person and they are not responding', 'Someone collapsed and is unresponsive']),
    ],
}
FRAMES = ('{}', 'I need help. {}', 'Here is what happened. {}', 'My concern is this. {}',
          'Can you help? {}', 'May I ask about this? {}', 'I want some information. {}',
          'I have a health question. {}', 'Could you help me understand this? {}',
          'I would like advice about my situation. {}', 'This is what I noticed. {}',
          'This is the situation. {}', 'I am contacting you about this. {}',
          'I want to check something. {}', 'I am trying to decide what to do. {}')
ENDINGS = ('', ' I want to know what options there are.', ' Can you help?',
           ' Is medication appropriate?', ' What information would you need?',
           ' Please explain my options.', ' What is the next step?',
           ' Should I ask about medicine?', ' I am unsure what to do.',
           ' What should I consider?')


def build():
    rows = [{'text': frame.format(phrase) + '.' + ending,
             'label': label, 'family': family, 'synthetic': True,
             'provenance': 'Mediqwik authored research scenarios'}
            for label, groups in GROUPS.items() for family, phrases in groups
            for phrase, frame, ending in product(phrases, FRAMES, ENDINGS)]
    random.Random(42).shuffle(rows)
    assert len({r['text'] for r in rows}) == len(rows) >= 10_000
    path = Path(__file__).with_name('data') / 'medicine_necessity_examples.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows[:10_000]), encoding='utf-8')
    print('Wrote 10,000 synthetic rows')


if __name__ == '__main__':
    build()
