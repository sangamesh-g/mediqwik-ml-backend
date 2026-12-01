"""Conservative lexical screening for a research prototype."""
import re
import unicodedata

from app.schemas import Assessment, Patient

EMERGENCY = {
    "possible_breathing_emergency": r"can(?:not|'t) breathe|unable to breathe|struggl(?:e|ing) to breathe|difficulty breathing|trouble breathing|shortness of breath",
    "possible_chest_emergency": r"chest (?:pain|pressure|tightness)",
    "possible_stroke": r"face droop(?:ing)?|facial droop|slurred speech|one[- ]sided weakness",
    "possible_loss_of_consciousness": r"unconscious|unresponsive|won't wake up|passed out",
    "possible_major_bleeding": r"(?:heavy|uncontrolled|severe) bleeding|bleeding (?:won't|will not) stop",
}

def screen(patient: Patient) -> Assessment:
    text = unicodedata.normalize("NFKC", patient.symptoms).casefold().replace("’", "'")
    flags = [name for name, pattern in EMERGENCY.items() if re.search(rf"\b(?:{pattern})\b", text)]
    if flags:
        return Assessment(routing="emergency", reasons=flags,
                          instruction="If these symptoms are present, call your local emergency number now.")
    intensity = re.search(r"\b(mild|moderate|severe|excruciating)\b", text)
    duration = re.search(r"\b\d+(?:\.\d+)?\s*(?:minutes?|hours?|days?|weeks?|months?)\b", text)
    onset = re.search(r"\b(sudden(?:ly)?|gradual(?:ly)?)\b", text)
    context = {"reported_intensity": patient.intensity, "reported_duration_hours": patient.duration_hours,
               "reported_onset": patient.onset, "intensity_mention": intensity.group() if intensity else None,
               "duration_mention": duration.group() if duration else None,
               "onset_mention": onset.group() if onset else None}
    severe = patient.intensity == "severe" or (intensity and intensity.group() in {"severe", "excruciating"})
    if severe and (patient.onset == "sudden" or (onset and onset.group().startswith("sudden"))) and re.search(r"\bheadache\b", text):
        return Assessment(routing="emergency", reasons=["sudden_severe_headache"], context=context,
                          instruction="Seek emergency medical care now.")
    if severe:
        return Assessment(routing="urgent", reasons=["reported_or_mentioned_severe_symptoms"], context=context,
                          instruction="Seek prompt medical assessment.")
    return Assessment(routing="undetermined", reasons=["urgency_not_established"], context=context,
                      instruction="Contact a healthcare professional for assessment.")
