"""Attach public label information for short, explicitly reported symptom lists."""
import re

from v2.medicine import MedicineAssessment
from v2.symptom_labels import ALIASES


REFERENCE_STATUSES = {
    'self_care', 'no_medication', 'insufficient_information',
    'incomplete_safety_context', 'no_supported_indication',
}


def symptom_relief(payload, assessment, directory):
    if assessment['medicine_lookup_status'] not in REFERENCE_STATUSES or payload.medical_history:
        return []
    context = payload.medication_context
    if context is not None and (
        context.mild_and_stable is False or MedicineAssessment.safety_blocks(context, payload.medical_history)
    ):
        return []

    description = ' '.join(payload.symptoms.casefold().split()).strip('.')
    description = re.sub(r'^i (?:have|am having) ', '', description)
    supported = set(directory.supported_symptoms)
    # Match the whole description. Partial word matches can turn negated
    # symptoms, third-party history, or a more complex report into a label result.
    phrase = description.removeprefix('mild ')
    if ALIASES.get(phrase, phrase) in supported:
        terms = [phrase]
    else:
        terms = [part.strip().removeprefix('mild ')
                 for part in re.split(r',\s*(?:and\s+)?|\s+and\s+', description)]
        if not all(ALIASES.get(term, term) in supported for term in terms):
            return []

    records = {row['label_url']: row for row in directory.records}
    results = directory.lookup(terms)['results']
    for entry in results:
        entry['reference_only'] = True
        for label in entry['label_references']:
            warnings = records[label['label_url']]['warnings']
            label['warnings'] = {
                section: passages for section, passages in warnings.items() if section != 'warnings'
            }
    return results
