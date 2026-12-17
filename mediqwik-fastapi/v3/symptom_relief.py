"""Attach public label information for supported, current symptom mentions."""

from v2.medicine import MedicineAssessment


REFERENCE_STATUSES = {
    'self_care', 'no_medication', 'insufficient_information',
    'incomplete_safety_context', 'no_supported_indication',
}


def symptom_relief(payload, assessment, directory, mentions):
    if assessment['medicine_lookup_status'] not in REFERENCE_STATUSES or payload.medical_history:
        return []
    context = payload.medication_context
    if context is not None and (
        context.mild_and_stable is False or MedicineAssessment.safety_blocks(context, payload.medical_history)
    ):
        return []

    terms = mentions.find(payload.symptoms)
    if not terms:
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
