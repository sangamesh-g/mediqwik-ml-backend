"""Local evidence checks and conservative referral rules."""
import json
from itertools import combinations, product

from predictor import mentions, normalize

EMERGENCY_SOURCE = "https://medlineplus.gov/ency/article/001927.htm"
RED_FLAGS = {
    "chest pain": "chest pain",
    "chest pressure": "chest pain",
    "shortness of breath": "breathing difficulty",
    "difficulty breathing": "breathing difficulty",
    "trouble breathing": "breathing difficulty",
    "can t breathe": "breathing difficulty",
    "cannot breathe": "breathing difficulty",
    "coughing up blood": "coughing up blood",
    "vomiting blood": "vomiting blood",
    "black stools": "possible gastrointestinal bleeding",
    "bloody stools": "possible gastrointestinal bleeding",
    "uncontrolled bleeding": "uncontrolled bleeding",
    "face drooping": "possible stroke sign",
    "slurred speech": "possible stroke sign",
    "new confusion": "altered mental status",
    "fainted": "loss of consciousness",
    "passed out": "loss of consciousness",
    "suicidal": "immediate safety concern",
}
SPL_ID = "0005aafa-08f8-4990-a54d-cc097195708f"
NAPROXEN_SPL_ID = "002052df-83ac-4efd-926c-b60a8f64cec4"
LABELS = {"acetaminophen": SPL_ID, "naproxen": NAPROXEN_SPL_ID}
LABEL_USES = {"fever", "headache", "muscle aches", "toothache", "backache"}


def symptom_measurements(patient):
    if not patient.symptoms:
        return [(patient.severity, patient.duration_days)]
    return [
        (symptom.severity if symptom.severity is not None else patient.severity,
         symptom.duration_days if symptom.duration_days is not None else patient.duration_days)
        for symptom in patient.symptoms
    ]


def severity_gaps(patient):
    measurements = symptom_measurements(patient)
    return [field for field, missing in (
        ("age", patient.age is None),
        ("severity", any(intensity is None for intensity, _ in measurements)),
        ("duration_days", any(duration is None for _, duration in measurements)),
        ("progression", patient.progression is None),
    ) if missing]


def assess_severity(patient):
    text = patient.symptom_text or ""
    structured = [(normalize(symptom.name), symptom) for symptom in patient.symptoms]
    flags = set(mentions(text, RED_FLAGS).values())
    for name, _ in structured:
        flags.update(mentions(name, RED_FLAGS).values())
    measurements = symptom_measurements(patient)
    flags.update("sudden severe pain" for (name, symptom), (intensity, _) in zip(structured, measurements)
                 if "pain" in name and symptom.onset == "sudden"
                 and intensity is not None and intensity >= 8)
    if flags:
        return dict(level="emergency", confidence=None, hospital_referral=True,
                    reason="Seek emergency evaluation now. Call your local emergency number.",
                    triggered_rules=sorted(flags), source=EMERGENCY_SOURCE)
    high_intensity = any(intensity is not None and intensity >= 8 for intensity, _ in measurements)
    if high_intensity or patient.progression == "rapidly_worsening" or patient.perioperative_heart_surgery:
        return dict(level="urgent", confidence=None, hospital_referral=True,
                    reason="Seek urgent in-person medical assessment.",
                    triggered_rules=[rule for active, rule in (
                        (high_intensity, "high reported symptom intensity"),
                        (patient.progression == "rapidly_worsening", "rapid worsening"),
                        (patient.perioperative_heart_surgery, "reported symptoms around heart surgery"),
                    ) if active])
    gaps = severity_gaps(patient)
    if not structured and not text.strip():
        gaps.insert(0, "symptoms")
    if gaps:
        return dict(level="insufficient_information", confidence=None, hospital_referral=False,
                    reason="The urgency assessment needs more details.", missing_information=gaps)
    prolonged = any(duration > 3 for _, duration in measurements)
    moderate = any(intensity >= 4 for intensity, _ in measurements)
    if prolonged or moderate or patient.age < 18 or patient.age >= 65 or patient.progression == "worsening":
        return dict(level="clinical_evaluation", confidence=None, hospital_referral=False,
                    reason="Age, symptom intensity, duration or progression warrants clinical evaluation.")
    if not structured:
        return dict(level="clinical_evaluation", confidence=None, hospital_referral=False,
                    reason="Confirm the symptoms as structured entries to complete the low-urgency screen.",
                    missing_information=["structured_symptoms"])
    return dict(level="low_apparent_urgency", confidence=None, hospital_referral=False,
                reason="The structured report did not trigger the implemented referral rules.")


def resolve(db, name):
    value = normalize(name)
    record = db.execute("SELECT ingredients FROM alias WHERE name=?", (value,)).fetchone()
    return tuple(json.loads(record[0])) if record else ()


def ingredients_verified(db, name):
    record = db.execute("SELECT verified FROM alias WHERE name=?", (normalize(name),)).fetchone()
    return bool(record and record[0])


def check_pair(db, left_name, left, right_name, right, within_product=False):
    records = []
    if not left or not right:
        return [dict(medicines=[left_name,right_name], status="unknown",
                     reason="One or both ingredient sets could not be verified.")]
    ingredient_pairs = combinations(left,2) if within_product else product(left,right)
    for first, second in ingredient_pairs:
        info = dict(medicines=[left_name,right_name], ingredients=[first,second])
        if first == second:
            records.append(dict(**info, status="duplicate_ingredient", severity="duplicate",
                                reason="The same active ingredient occurs in both products."))
            continue
        pair = tuple(sorted((first,second)))
        matches = db.execute(
            "SELECT severity,source,first_id,second_id FROM ddi WHERE first=? AND second=? "
            "ORDER BY source,severity", pair
        ).fetchall()
        if matches:
            records.append(dict(**info, status="known_interaction",
                                evidence=[dict(severity=level, source=source, drug_ids=[a,b])
                                          for level,source,a,b in matches]))
        else:
            covered = db.execute("SELECT COUNT(*) FROM ddi_drug WHERE name IN (?,?)",pair).fetchone()[0]
            status = "no_documented_interaction" if covered == 2 else "unknown"
            records.append(dict(**info, status=status,
                                reason="No pair in the local snapshot." if covered == 2 else
                                "The local snapshot lacks coverage for at least one ingredient."))
    return records


def regimen_interactions(db, names):
    resolved = [(name, resolve(db,name)) for name in names]
    records = [record for (a,x),(b,y) in combinations(resolved,2)
               for record in check_pair(db,a,x,b,y)]
    for name, ingredients in resolved:
        if len(ingredients) > 1:
            records.extend(check_pair(db,name,ingredients,name,ingredients,within_product=True))
        if not ingredients:
            records.append(dict(medicines=[name],status="unknown", reason="Product could not be resolved."))
    return records


def assess_candidate(db, candidate, patient, observed, missing, severity):
    name = candidate["medicine"]
    preferred = db.execute("SELECT ingredients FROM medicine WHERE code=?",
                           (candidate.pop("code"),)).fetchone()
    ingredients = tuple(json.loads(preferred[0])) if preferred else ()
    if ingredients:
        candidate["ingredients"] = ingredients
    current = [(value, resolve(db,value)) for value in patient.current_medications or []]
    allergy_ingredients = {item for value in patient.allergies or [] for item in resolve(db,value)}
    allergies = {normalize(value) for value in patient.allergies or []}
    interactions = [record for value, active in current
                    for record in check_pair(db,name,ingredients,value,active)]
    if len(ingredients) > 1:
        interactions.extend(check_pair(db,name,ingredients,name,ingredients,within_product=True))
    rejected = []
    review = []
    unavailable = []
    if allergies & (set(ingredients) | {normalize(name)}) or allergy_ingredients.intersection(ingredients):
        rejected.append("Reported allergy matches the product or an active ingredient.")
    if any(i["status"] == "duplicate_ingredient" for i in interactions):
        rejected.append("Duplicate active ingredient with a reported current medicine.")
    if any(e["severity"].casefold() == "major" for i in interactions for e in i.get("evidence", [])):
        rejected.append("Major interaction in the local DDInter data.")
    elif any(i["status"] == "known_interaction" for i in interactions):
        review.append("Documented interaction requires clinical review.")
    if any(i["status"] == "unknown" for i in interactions):
        unavailable.append("Interaction coverage or ingredient identity is incomplete.")
    if any(not ingredients_verified(db,value) for value,_ in current):
        unavailable.append("A reported medicine lacks verified product composition.")
    ingredient = ingredients[0] if len(ingredients) == 1 else None
    label_id = LABELS.get(ingredient)
    if label_id and db.execute("SELECT 1 FROM spl WHERE id=?", (label_id,)).fetchone():
        source = f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={label_id}"
        candidate["source"] = source
        indication = sorted(LABEL_USES & observed)
        if indication:
            candidate["indication"] = {"label_uses_matching_report": indication, "source": source}
        else:
            unavailable.append("Reported symptoms do not establish a match to the reviewed label uses.")
        label_review = [
            (patient.liver_condition, "The reviewed label calls for clinician review in liver disease."),
            (patient.pregnant, "The reviewed label calls for professional review during pregnancy."),
            (patient.heavy_alcohol_use, "The reviewed label warns of liver risk with heavy daily drinking."),
            (patient.kidney_condition, "Reported kidney disease requires clinical review."),
            (patient.age is not None and patient.age < 18,
             "Pediatric presentation is outside this prototype's eligibility scope."),
        ]
        if ingredient == "acetaminophen":
            label_review.append((any("warfarin" in active for _,active in current),
                                 "The reviewed label calls for professional review with warfarin."))
        else:
            if patient.perioperative_heart_surgery or patient.pain_reliever_reaction:
                rejected.append("The reviewed label prohibits use around heart surgery or after an allergic reaction to a pain reliever or fever reducer.")
            if any(value is None for value in (patient.perioperative_heart_surgery,
                                               patient.pain_reliever_reaction,
                                               patient.stomach_bleeding_risk)):
                unavailable.append("Naproxen screening requires heart surgery, pain reliever reaction and bleeding history.")
            label_review.extend([
                (patient.stomach_bleeding_risk or (patient.age is not None and patient.age >= 60),
                 "The reviewed label warns of an elevated stomach bleeding risk."),
                (bool(current), "The reviewed label calls for professional review when taking another medicine."),
                (any(set(active) & {"acetylsalicylic acid", "ibuprofen", "naproxen"} for _,active in current),
                 "The reviewed label identifies concurrent NSAID use as a bleeding risk."),
            ])
        review.extend(reason for active, reason in label_review if active)
        if any(duration is not None and duration >= 3
               for s, (_, duration) in zip(patient.symptoms, symptom_measurements(patient))
               if normalize(s.name) == "fever"):
            review.append("Fever duration meets this prototype's review threshold.")
    else:
        unavailable.append("Product-specific indications, contraindications and restrictions are unverified.")
    if patient.allergies:
        review.append("Reported allergies require review of product-specific inactive ingredients and cross-reactivity.")
    if patient.pain_reliever_reaction and ingredient != "naproxen":
        review.append("The reported pain reliever reaction requires ingredient and cross-reactivity review.")
    if patient.existing_conditions:
        review.append("Reported conditions require clinician review for drug–disease suitability.")
    if any(normalize(s.name) not in observed for s in patient.symptoms):
        unavailable.append("At least one reported symptom is outside the model vocabulary.")
    if missing:
        unavailable.append("Patient safety information is incomplete.")
    if severity["level"] == "insufficient_information":
        unavailable.append("Urgency could not be assessed with the available details.")
    elif severity["level"] != "low_apparent_urgency":
        review.append("The referral assessment does not support an eligible medicine candidate.")
    status = ("rejected" if rejected else "requires_review" if review else
              "insufficient_information" if unavailable else "passes_available_checks")
    candidate.update(safety_status=status, warnings=rejected+review+unavailable)
    return candidate, interactions

