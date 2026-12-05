"""Explainable English symptom extraction and conservative assertion scoping."""

import re
from difflib import get_close_matches

ALIASES = {
    "headache": "headache|head is hurting|head hurts|head pain",
    "runny nose": "runny nose|nose keeps dripping|nose is dripping|nasal discharge",
    "breathing difficulty": "difficulty breathing|trouble breathing|short(ness)? of breath|struggling to breathe|cannot breathe|can't breathe|unable to breathe|breathless(ness)?|gasping for air",
    "chest pain": "chest pain|chest pressure|chest tightness|pain in (my |the )?chest",
    "nausea": "nausea|nauseous|feel like throwing up|feeling sick",
    "vomiting": "vomiting|threw up|throwing up",
    "excessive thirst": "excessive thirst|extremely thirsty|always thirsty|very thirsty|polydipsia",
    "frequent urination": "frequent urination|urinating frequently|peeing (a lot|frequently)|polyuria",
    "fever": "fever|high temperature",
    "cough": "cough(ing)?",
    "sore throat": "sore throat|throat hurts",
    "sneezing": "sneez(e|ing)",
    "rash": "rash|scaly patches|skin eruption",
    "itching": "itch(ing|y|iness)|pruritus",
    "fatigue": "fatigue|tired(ness)?|exhaust(ion|ed)",
    "abdominal pain": "abdominal pain|stomach (pain|ache)|stomachache|belly pain",
    "diarrhea": "diarrh(ea|oea)",
    "constipation": "constipat(ed|ion)",
    "dizziness": "dizz(y|iness)|light[ -]?headed(ness)?",
    "sweating": "sweat(ing|y)",
    "muscle pain": "muscle (pain|aches?)|myalgia",
    "nasal congestion": "nasal congestion|stuffy nose|blocked nose",
    "back pain": "back pain|backache",
    "joint pain": "joint (pain|aches?)",
    "loss of consciousness": "loss of consciousness|unconscious|passed out",
    "bleeding": "bleeding",
    "facial droop": "facial droop|face (is )?droop(ing)?",
    "arm weakness": "arm weakness|weakness in (my |one )?arm",
    "speech difficulty": "slurred speech|difficulty speaking",
}
MATCHERS = {name: re.compile(r"\b(?:" + pattern + r")\b", re.I) for name, pattern in ALIASES.items()}
NEGATED = re.compile(r"\b(?:no|not|without|denies|never had|don't have|doesn't have|didn't have|negative for)\b", re.I)
PAST = re.compile(r"\b(?:last (?:year|month|week)|years? ago|used to|previously|in childhood|as a child|resolved)\b", re.I)
FAMILY = re.compile(r"\b(?:my (?:father|mother|sister|brother|child|son|daughter|parent|grandmother|grandfather)|family history)\b", re.I)
UNCERTAIN = re.compile(r"\b(?:maybe|possibly|might|unsure|not sure|i think)\b", re.I)
DURATION = re.compile(r"\b(?:for|over|past|last|since)\s+(?:the\s+)?(\d+|one|two|three|four|five|six|seven|a|an|several)\s+(hours?|days?|weeks?|months?|years?)\b", re.I)
CLAUSE = re.compile(r"[;!?\n]+|(?<!\d)\.(?!\d)|\s+\b(?:but|however|whereas)\b\s+|[, ]+\b(?:and\s+)?(?=(?:i (?:have|had|feel|am|developed|don't|do not)|my (?:father|mother|brother|sister))\b)", re.I)
LOCATIONS = re.compile(r"\b(?:head|chest|throat|nose|arms?|legs?|back|abdomen|stomach|face|left side|right side)\b", re.I)
PROFILE_CUES = re.compile(r"\b(?:diagnosed with|history of|allergic to|allergy to|currently take|"
                          r"i take|i am taking|i'm taking)\b", re.I)


def canonical(name):
    name = re.sub(r"\s+", " ", name.casefold()).strip()
    unqualified = re.sub(r"^(?:mild|moderate|severe)\s+", "", name)
    for label, pattern in MATCHERS.items():
        if pattern.fullmatch(name) or pattern.fullmatch(unqualified):
            return label
    return name


def extract(request):
    symptoms, groups, conflicts = [], [], []
    text = request.symptom_text
    for clause in CLAUSE.split(text):
        clause = clause.strip(" ,.")
        if not clause:
            continue
        matches = [(m.start(), m.end(), name, m.group()) for name, pattern in MATCHERS.items()
                   for m in pattern.finditer(clause)]
        if not matches:
            for word in re.finditer(r"\b[a-z]{5,}\b", clause, re.I):
                near = get_close_matches(word.group().lower(),
                                         [key for key in MATCHERS if " " not in key], 1, .84)
                if near and word.group().lower() != near[0]:
                    matches.append((word.start(), word.end(), near[0], word.group()))
        indices = []
        timelines = list(DURATION.finditer(clause))
        for start, end, name, surface in sorted(matches):
            if name == "vomiting" and re.search("feel like $", clause[:start], re.I):
                continue
            prefix = clause[:start]
            scope = re.split(r"\b(?:now|currently|i also have|i have|i feel|with)\b",
                             prefix, flags=re.I)[-1]
            uncertain = bool(UNCERTAIN.search(scope)) or not MATCHERS[name].fullmatch(surface)
            suffix = clause[end:]
            negated = bool(NEGATED.search(scope)) and not bool(UNCERTAIN.search(scope))
            historical = bool(PAST.search(scope)) or bool(re.search(r"\b(?:i|he|she|they) had\b", scope, re.I)) or (
                bool(PAST.search(suffix)) and not bool(DURATION.search(clause)))
            negated = negated or bool(re.match(r"\s+(?:is |was )?(?:absent|denied)\b", suffix, re.I))
            onset = next(iter(re.findall(r"\b(sudden(?:ly)?|gradual(?:ly)?)\b", clause, re.I)), None)
            intensity = next(iter(re.findall(r"\b(severe|mild|moderate|extreme(?:ly)?)\b", clause, re.I)), None)
            local_timeline = DURATION.search(suffix.split(",", 1)[0])
            timeline = timelines[0] if len(timelines) == 1 else local_timeline
            days = None
            if timeline:
                number, unit = (value.lower().rstrip("s") for value in timeline.groups())
                number = int(number) if number.isdigit() else {
                    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                    "six": 6, "seven": 7,
                }.get(number)
                factor = {"hour": 1 / 24, "day": 1, "week": 7}.get(unit)
                days = number * factor if number is not None and factor is not None else None
            progression = next(iter(re.findall(r"\b(worsening|improving|stable|persistent)\b", clause, re.I)), None)
            indices.append(len(symptoms))
            symptoms.append(dict(name=name, surface=surface, assertion="negated" if negated else
                                 "uncertain" if uncertain else "present",
                                 temporality="historical" if historical else "current",
                                 experiencer="family" if FAMILY.search(prefix) else "patient",
                                 duration=timeline.group() if timeline else None, duration_days=days,
                                 severity=intensity, onset=onset, progression=progression,
                                 locations=sorted(set(LOCATIONS.findall(clause.casefold()))), source="text"))
        if indices:
            groups.append(dict(text=clause, symptom_indices=indices))
    structured = []
    for symptom in request.symptoms:
        name = canonical(symptom.name)
        for prior in symptoms:
            if prior["name"] == name and prior["experiencer"] == "patient":
                if prior["assertion"] == "negated" or prior["temporality"] == "historical":
                    conflicts.append(f"Conflicting text and structured assertions for {name}")
                if symptom.onset and prior["onset"] and not prior["onset"].startswith(symptom.onset):
                    conflicts.append(f"Conflicting onset for {name}")
                if (symptom.duration_days is not None and prior["duration_days"] is not None
                        and abs(symptom.duration_days - prior["duration_days"]) > .5):
                    conflicts.append(f"Conflicting duration for {name}")
                if symptom.severity is not None and (
                    (symptom.severity <= 3 and prior["severity"] in {"severe", "extreme", "extremely"})
                    or (symptom.severity >= 8 and prior["severity"] == "mild")
                ):
                    conflicts.append(f"Conflicting severity for {name}")
        structured.append(len(symptoms))
        symptoms.append(dict(name=name, surface=symptom.name, assertion="present", temporality="current",
                             experiencer="patient", source="structured", severity=symptom.severity,
                             duration_days=symptom.duration_days, onset=symptom.onset,
                             progression=None, duration=None, locations=[]))
    if structured:
        groups.append(dict(text=", ".join(symptoms[i]["name"] for i in structured),
                           symptom_indices=structured))
    reported = {}
    for key, cue in {
        "conditions": r"(?:i (?:was |have been )?diagnosed with|i have a history of)",
        "medications": r"(?:i (?:currently )?take|i am taking|i'm taking)",
        "allergies": r"(?:i am allergic to|i'm allergic to|i have an allergy to)",
    }.items():
        reported[key] = [value.strip() for value in re.findall(cue + r"\s+([^.;!?\n]+)", text, re.I)]
    return symptoms, groups, sorted(set(conflicts)), reported


def active(row):
    return row["assertion"] == "present" and row["temporality"] == "current" and row["experiencer"] == "patient"


def evidence_views(text, symptoms, groups, mode="combined"):
    active_names = [[symptoms[i]["name"] for i in group["symptom_indices"] if active(symptoms[i])]
                    for group in groups]
    mixed = any(not active(symptom) for symptom in symptoms) or bool(PROFILE_CUES.search(text))
    views = []
    if (mode != "groups" or not groups) and text.strip() and not mixed:
        names = list(dict.fromkeys(name for row in active_names for name in row))
        views.append((text.strip(), names, None))
    if mode != "whole" or not views:
        views.extend((", ".join(dict.fromkeys(names)), list(dict.fromkeys(names)), index)
                     for index, names in enumerate(active_names) if names)
    return views
