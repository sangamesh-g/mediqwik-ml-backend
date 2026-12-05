"""Independent referral rules and positive-only medication safety checks."""

import json
import re
from itertools import combinations, product

from .context import active
from .datasets import DDINTER, connect, normalize
from .schemas import Urgency

CHEST = "https://www.nhs.uk/symptoms/chest-pain/"
BREATH = "https://www.nhs.uk/symptoms/shortness-of-breath/"
STROKE = "https://www.nhs.uk/conditions/stroke/symptoms/"
FIRST_AID = "https://www.resus.org.uk/professional-library/2025-resuscitation-guidelines/first-aid-guidelines"
RISK_FIELDS = ("pregnant", "kidney_condition", "liver_condition", "heavy_alcohol_use",
               "pain_reliever_reaction", "perioperative_heart_surgery", "stomach_bleeding_risk")


def assess_urgency(patient, symptoms):
    current = [row for row in symptoms if active(row) or
               (row["assertion"] == "uncertain" and row["temporality"] == "current" and
                row["experiencer"] == "patient")]
    names = {row["name"] for row in current}
    flags, sources = [], set()
    if "chest pain" in names and names.intersection({"breathing difficulty", "sweating", "nausea", "dizziness"}):
        flags.append("Current chest pain with " + ", ".join(sorted(
            names.intersection({"breathing difficulty", "sweating", "nausea", "dizziness"}))))
        sources.add(CHEST)
    for row in current:
        severity = row["severity"] if row["severity"] is not None else patient.severity
        severe = (isinstance(severity, int) and severity >= 8) or severity in {"severe", "extreme", "extremely"}
        onset = row["onset"] or ""
        if row["name"] == "chest pain" and onset.lower().startswith("sudden") and severe:
            flags.append("Sudden severe chest pain")
            sources.add(CHEST)
        if row["name"] == "breathing difficulty" and (
            severe or re.search(r"cannot breathe|can't breathe|unable to breathe|gasping", row["surface"], re.I)
        ):
            flags.append("Severe breathing difficulty")
            sources.add(BREATH)
    for name in sorted(names & {"facial droop", "arm weakness", "speech difficulty"}):
        flags.append(f"Possible current stroke sign: {name}")
        sources.add(STROKE)
    if "loss of consciousness" in names:
        flags.append("Possible current loss of consciousness")
        sources.add(FIRST_AID)
    if flags:
        return Urgency(level="emergency", hospital_referral=True,
                       reason="Seek emergency help now. Call your local emergency services.",
                       red_flags=sorted(set(flags)), sources=sorted(sources))
    if names.intersection({"breathing difficulty", "chest pain"}):
        return Urgency(level="urgent_clinical_evaluation",
                       reason="Current chest pain or breathing difficulty warrants clinical assessment.",
                       sources=[CHEST, BREATH])
    return Urgency(level="insufficient_information",
                   reason="The available evidence and rule coverage cannot establish an urgency level.")


def ingredient_name(name):
    value = normalize(name)
    return {"paracetamol": "acetaminophen", "aspirin": "acetylsalicylic acid",
            "naproxen sodium": "naproxen", "diphenhydramine hcl": "diphenhydramine",
            "diphenhydramine hydrochloride": "diphenhydramine",
            "dextromethorphan hydrobromide": "dextromethorphan",
            "phenylephrine hydrochloride": "phenylephrine"}.get(value, value)


def label_findings(patient, item):
    """Match narrow, explicitly stated warnings from this product's label."""
    if item is None:
        return [], []
    sections = item["label_sections"]
    do_not_use = normalize(" ".join(sections.get("do_not_use", [])))
    warnings = normalize(" ".join(
        phrase for key in ("warnings", "ask_doctor", "pregnancy_or_breast_feeding", "pregnancy")
        for phrase in sections.get(key, [])))
    blockers, review = [], []
    if patient.perioperative_heart_surgery and "heart surgery" in do_not_use:
        blockers.append("The product label excludes use right before or after heart surgery.")
    checks = (
        (patient.pain_reliever_reaction, "allergic reaction to any other pain reliever",
         "The label excludes prior allergic reactions to other pain relievers. Clarify the reported reaction.",
         do_not_use),
        (patient.pregnant, "pregnant", "The label calls for pregnancy-specific professional review.", warnings),
        (patient.kidney_condition, "kidney disease", "The label flags kidney disease.", warnings),
        (patient.liver_condition, "liver", "The label flags liver-related risk.", warnings),
        (patient.heavy_alcohol_use, "alcoholic drinks", "The label warns about heavy alcohol use.", warnings),
        (patient.stomach_bleeding_risk, "stomach bleeding", "The label warns about stomach bleeding.", warnings),
        (patient.age is not None and patient.age >= 60, "age 60 or older",
         "The label identifies age 60 or older as a bleeding risk factor.", warnings),
    )
    review.extend(message for enabled, phrase, message, section in checks if enabled and phrase in section)
    if patient.age is not None:
        directions = normalize(" ".join(sections.get("dosage_and_administration", [])))
        for match in re.finditer(
            r"(?:children|child)\s+(?:under|younger than)\s+(\d+)\s+years?[^.;]{0,65}(?:ask|consult|do not use)",
            directions
        ):
            if patient.age < int(match.group(1)):
                review.append("The label contains an age restriction that requires professional review.")
                break
    return blockers, review


class MedicationSafety:
    def __init__(self, catalog):
        self.catalog = catalog
        self.aliases = {}
        for item in catalog.values():
            for name in [item["label"], *item["brands"], *item["generic_names"]]:
                self.aliases.setdefault(normalize(name), set()).add(
                    tuple(sorted({ingredient_name(value) for value in item["ingredients"]})))

    def _ingredients(self, connection, name):
        key = normalize(name)
        matches = self.aliases.get(key)
        if matches:
            return list(next(iter(matches))) if len(matches) == 1 else []
        values = connection.execute("SELECT ingredients FROM alias WHERE name = ? AND verified = 1",
                                    (key,)).fetchone()
        if values:
            return sorted({ingredient_name(value) for value in json.loads(values[0])})
        generic = ingredient_name(key)
        rows = connection.execute("SELECT name FROM ddi_drug WHERE name = ?", (generic,)).fetchone()
        return [generic] if rows else []

    def screen(self, request, candidates=(), reported=None, emergency=False):
        reported = reported or {}
        proposed = [(name, None) for name in request.proposed_medications]
        proposed.extend((item["label"], item) for item in candidates)
        if emergency:
            return [], [dict(medicine=name, status="blocked_by_emergency_assessment")
                        for name, _ in proposed], []
        current = list(dict.fromkeys([*request.current_medications, *reported.get("medications", [])]))
        allergies = [*request.allergies, *reported.get("allergies", [])]
        interactions, review, rejected = [], [], []
        with connect() as connection:
            entries = [(name, self._ingredients(connection, name), None, False, False) for name in current]
            for name, item in proposed:
                alternative = item is not None
                ingredients = ([ingredient_name(value) for value in item["ingredients"]]
                               if item else self._ingredients(connection, name))
                if item is None:
                    exact = [label for label in self.catalog.values()
                             if normalize(name) in {normalize(value) for value in label["brands"]}]
                    item = exact[0] if len(exact) == 1 else None
                entries.append((name, sorted(set(ingredients)), item, True, alternative))
            affected = set()
            for (i, a), (j, b) in combinations(enumerate(entries), 2):
                if a[3] and b[3] and (a[4] or b[4]):
                    # Retrieved labels are independent alternatives, not a proposed regimen.
                    continue
                for ingredient in sorted(set(a[1]) & set(b[1])):
                    interactions.append(dict(products=[a[0], b[0]], ingredients=[ingredient],
                                             status="duplicate_active_ingredient"))
                    affected.update((i, j))
                for first, second in sorted({tuple(sorted(pair)) for pair in product(a[1], b[1])
                                             if pair[0] != pair[1]}):
                    hits = connection.execute(
                        "SELECT DISTINCT severity, source FROM ddi WHERE first = ? AND second = ? "
                        "ORDER BY severity, source", (first, second)).fetchall()
                    if hits:
                        interactions.append(dict(products=[a[0], b[0]], ingredients=[first, second],
                                                 status="interaction_detected", source=DDINTER,
                                                 evidence=[dict(severity=s, snapshot=p) for s, p in hits]))
                        affected.update((i, j))
            allergy_ingredients = {ingredient_name(name) for name in allergies}
            for allergy in allergies:
                allergy_ingredients.update(self._ingredients(connection, allergy))
            for index, (name, ingredients, item, is_proposed, alternative) in enumerate(entries):
                if not is_proposed:
                    continue
                missing = [field for field in (*RISK_FIELDS, "age") if getattr(request, field) is None]
                if not request.allergies and not reported.get("allergies"):
                    missing.append("allergy_history")
                if not current:
                    missing.append("current_medication_history")
                blockers, label_review = label_findings(request, item)
                reasons = [*blockers, *label_review]
                if set(ingredients) & allergy_ingredients or normalize(name) in {normalize(a) for a in allergies}:
                    status = "contraindicated_based_on_reported_allergy"
                    reasons.append("Reported allergy matches a proposed product or ingredient.")
                elif blockers:
                    status = "contraindicated_by_product_label"
                elif index in affected:
                    status = "interaction_or_duplicate_detected"
                    reasons.append("Review the recorded interaction or ingredient overlap.")
                elif not ingredients or item is None or missing or not alternative:
                    status = "insufficient_information"
                else:
                    status = "requires_professional_review"
                if not alternative:
                    reasons.append("Verified indication compatibility has not been established for this proposal.")
                if not ingredients:
                    reasons.append("Active ingredients could not be resolved.")
                if any(getattr(request, field) is True for field in RISK_FIELDS):
                    reasons.append("Review the reported risk factors against the product-specific label.")
                if request.existing_conditions or reported.get("conditions"):
                    reasons.append("Review existing conditions against the product-specific label.")
                if item and item["prescription_status"] == "HUMAN PRESCRIPTION DRUG":
                    reasons.append("Prescription-only product. Licensed prescriber review is required.")
                entry = dict(medicine=name, ingredients=ingredients, status=status, reasons=reasons,
                             missing_information=missing, interaction_coverage="unknown",
                             patient_risk_factors={field: getattr(request, field) for field in RISK_FIELDS},
                             age=request.age, label=item)
                (rejected if status.startswith(("contraindicated", "interaction")) else review).append(entry)
        return review, rejected, interactions
