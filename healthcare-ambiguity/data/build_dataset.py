"""Builds data/healthcare_ambiguity_dataset.csv (HIAD) from hand-written, synthetic examples.

Every instruction below was written by the project author. No real patient data, no hospital
or clinician sources. Items are non-clinical wording exercises, not medical guidance.
Run:  python data/build_dataset.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import (DATASET_COLUMNS, DATASET_PATH, LABEL_TO_PHENOMENON, template_clarification,  # noqa: E402
                       template_explanation)

# (instruction, phrase[, custom explanation][, note]) -------------------------------------------
TEMPORAL_U = [
    ("Use the cream later.", "later"),
    ("Take the medicine sometime tonight.", "sometime tonight"),
    ("Apply the medication after that.", "after that",
     None, "Context-dependent: 'after that' has no antecedent event in this standalone sentence."),
    ("Take the tablet soon.", "soon"),
    ("Use the eye drops later today.", "later today"),
    ("Start the new course soon.", "soon"),
    ("Apply the ointment when you get a chance.", "when you get a chance"),
    ("Take the capsule at some point today.", "at some point today"),
    ("Use the spray in a while.", "in a while"),
    ("Take the syrup shortly.", "shortly"),
    ("Rinse the area afterwards.", "afterwards"),
    ("Apply the lotion sometime this week.", "sometime this week"),
    ("Take the pill sometime today.", "sometime today"),
    ("Use the inhaler a bit later.", "a bit later"),
    ("Apply the gel later on.", "later on"),
    ("Take the next dose later.", "later"),
    ("Change the dressing later this evening.", "later this evening"),
    ("Start the new cream when ready.", "when ready"),
    ("Take the vitamin sometime in the evening.", "sometime in the evening"),
    ("Use the nasal spray eventually.", "eventually"),
    ("Apply the cream at some stage.", "at some stage"),
    ("Remove the bandage in due course.", "in due course"),
    ("Use the mouthwash after a while.", "after a while"),
    ("Take the medication at your convenience.", "at your convenience"),
    ("Take the second tablet sometime later.", "sometime later"),
    ("Apply the cream as soon as possible.", "as soon as possible"),
    ("Take the tablet at some time tomorrow.", "at some time tomorrow"),
    ("Apply the cream sometime tomorrow.", "sometime tomorrow"),
    ("Reapply the cream later.", "later"),
    ("Take the capsule later tonight.", "later tonight"),
    ("Use the gel soon.", "soon"),
    ("Put the drops in your eyes soon after.", "soon after"),
    ("Rub the ointment in when you are ready.", "when you are ready"),
]
TEMPORAL_A = [
    ("Take the tablet at 10 on Friday.", "at 10 on Friday",
     "The time 'at 10 on Friday' has no am/pm or part of day, so it could mean morning or evening."),
    ("Apply the gel at 8 tomorrow.", "at 8 tomorrow",
     "The time 'at 8 tomorrow' has no am/pm or part of day, so it could mean morning or evening."),
    ("Take the pill at 6 on Sunday.", "at 6 on Sunday",
     "The time 'at 6 on Sunday' has no am/pm or part of day, so it could mean morning or evening."),
    ("Use the ointment at 7 on Wednesday.", "at 7 on Wednesday",
     "The time 'at 7 on Wednesday' has no am/pm or part of day, so it could mean morning or evening."),
    ("Use the drops until the end of next week.", "the end of next week",
     "The phrase 'the end of next week' could mean Friday or the end of the weekend."),
    ("Stop the drops the week after next.", "the week after next",
     "The phrase 'the week after next' can be read as two weeks from now or the week following next week."),
    ("Start the cream by Monday.", "by Monday",
     "The phrase 'by Monday' could mean before Monday or on Monday."),
]
FREQUENCY_U = [
    ("Apply the cream regularly.", "regularly"),
    ("Use the medication frequently.", "frequently"),
    ("Take it occasionally.", "occasionally", None,
     "Standalone fragment: 'it' has no antecedent, but the dominant issue annotated is the frequency word."),
    ("Take one tablet as needed.", "as needed", None,
     "'as needed' without any minimum interval or maximum count leaves frequency unspecified."),
    ("Use the cream often.", "often"),
    ("Apply the lotion from time to time.", "from time to time"),
    ("Use the spray every now and then.", "every now and then"),
    ("Take the supplement periodically.", "periodically"),
    ("Use the ointment sometimes.", "sometimes"),
    ("Apply the gel now and then.", "now and then"),
    ("Use the drops as often as possible.", "as often as possible"),
    ("Apply the cream every so often.", "every so often"),
    ("Take the tablet when necessary.", "when necessary"),
    ("Use the inhaler when needed.", "when needed"),
    ("Take the capsule once in a while.", "once in a while"),
    ("Apply the lotion several times a day.", "several times a day"),
    ("Use the spray multiple times a day.", "multiple times a day"),
    ("Apply the cream a few times a week.", "a few times a week"),
    ("Use the gel most days.", "most days"),
    ("Apply the cream regularly throughout the day.", "regularly"),
    ("Take the medicine occasionally with food.", "occasionally"),
    ("Use the mouthwash frequently during the day.", "frequently"),
    ("Reapply the lotion as needed.", "as needed"),
    ("Use the eye drops as required.", "as required"),
    ("Take the tablet periodically through the week.", "periodically"),
    ("Apply the ointment often to the dry area.", "often"),
    ("Use the nasal spray regularly.", "regularly"),
    ("Take the syrup frequently.", "frequently"),
    ("Apply the gel sometimes during the week.", "sometimes"),
    ("Use the cream many times a day.", "many times a day"),
    ("Use the patch occasionally.", "occasionally"),
    ("Apply the balm as often as you can.", "as often as you can"),
    ("Take the tablet every now and then with water.", "every now and then"),
    ("Take one capsule when required.", "when required"),
    ("Use the lotion on and off.", "on and off"),
    ("Apply the cream now and again.", "now and again"),
]
FREQUENCY_A = [
    ("Apply the cream biweekly.", "biweekly",
     "The word 'biweekly' can mean twice a week or once every two weeks."),
    ("Take the tablet bimonthly.", "bimonthly",
     "The word 'bimonthly' can mean twice a month or once every two months."),
    ("Use the patch biweekly.", "biweekly",
     "The word 'biweekly' can mean twice a week or once every two weeks."),
    ("Use the lotion bimonthly.", "bimonthly",
     "The word 'bimonthly' can mean twice a month or once every two months."),
]
QUANTITY_U = [
    ("Apply a small amount.", "a small amount"),
    ("Use some cream.", "some"),
    ("Take a few drops.", "a few"),
    ("Apply a small amount of cream to the rash.", "a small amount"),
    ("Apply a large amount of ointment.", "a large amount"),
    ("Use a generous amount of lotion.", "a generous amount"),
    ("Take a couple of tablets.", "a couple of"),
    ("Put a few drops in the ear.", "a few"),
    ("Use a little cream on the area.", "a little"),
    ("Apply a bit of ointment.", "a bit of"),
    ("Take several tablets.", "several"),
    ("Use some ointment on the affected area.", "some"),
    ("Apply the right amount of gel.", "the right amount"),
    ("Use an appropriate amount of cream.", "an appropriate amount"),
    ("Use a sufficient amount of the lotion.", "a sufficient amount"),
    ("Apply a liberal amount of cream.", "a liberal amount"),
    ("Use enough cream.", "enough", None,
     "Bare 'enough' gives no criterion. 'enough ... to cover the area' would count as a functional criterion (Clear)."),
    ("Apply enough ointment.", "enough"),
    ("Use enough lotion on the area.", "enough"),
    ("Add a small amount of powder to the water.", "a small amount"),
    ("Mix a little powder with water.", "a little"),
    ("Take a few capsules.", "a few"),
    ("Use some drops in each eye.", "some"),
    ("Apply some gel twice daily.", "some"),
    ("Take some tablets at night.", "some"),
    ("Apply a moderate amount of lotion.", "a moderate amount"),
    ("Use a tiny amount of ointment.", "a tiny amount"),
    ("Apply a decent amount of gel.", "a decent amount"),
    ("Use a good amount of cream.", "a good amount"),
    ("Use a lot of cream.", "a lot of"),
    ("Apply a small amount twice daily.", "a small amount"),
    ("Put several drops into the eye.", "several"),
    ("Apply plenty of cream.", "plenty of"),
    ("Use lots of lotion.", "lots of"),
    ("Apply a dab of ointment.", "a dab of"),
    ("Use a squirt of gel.", "a squirt of"),
    ("Apply a dollop of cream.", "a dollop of"),
    ("Take the usual amount of syrup.", "the usual amount"),
    ("Use a sufficient quantity of ointment.", "a sufficient quantity"),
]
QUANTITY_A = [
    ("Put two drops in your eyes.", "two drops in your eyes",
     "It is unclear whether 'two drops in your eyes' means two drops in each eye or two drops in total."),
    ("Apply one gram of cream to your hands and feet.", "one gram of cream to your hands and feet",
     "It is unclear whether 'one gram' applies to each body part or to all of them together."),
    ("Apply one fingertip unit of cream to your arms and legs.", "one fingertip unit of cream to your arms and legs",
     "It is unclear whether 'one fingertip unit' applies to each limb or to all of them together."),
]
REFERENCE_A = [
    ("Apply the cream and gel. Use it before bed.", "it"),
    ("Take the tablet and the capsule. Swallow it with water.", "it"),
    ("Use the spray and the inhaler. Shake it first.", "it"),
    ("Apply the ointment and the lotion. Keep it away from your eyes.", "it"),
    ("You have a patch and a bandage. Remove it after bathing.", "it"),
    ("Mix the powder with the syrup. Store it in the fridge.", "it"),
    ("Use the gel and the ointment. Keep it in the fridge.", "it"),
    ("Take the tablets with the capsules. Do not crush them.", "them"),
    ("Apply the gel with the cream. Wash it off gently.", "it"),
    ("Place the patch over the bandage. Press it firmly.", "it"),
    ("Dissolve the tablet in the syrup. Drink it slowly.", "it"),
    ("Take the pill and the capsule together. Do not chew it.", "it"),
    ("Use the spray and the lotion. Shake it well.", "it"),
    ("Apply the ointment over the gel. Let it dry.", "it"),
    ("Take the tablet with the syrup. Keep it cool.", "it"),
    ("Use the cream and the ointment. Do not share it.", "it"),
    ("Place the patch next to the bandage. Replace it weekly.", "it"),
    ("Combine the powder and the gel. Apply it to the area.", "it"),
    ("Use the drops with the tablets. Keep them away from heat.", "them"),
    ("Apply the creams next to the lotions. Rub them in gently.", "them"),
    ("Take the capsule and the tablet. Break it in half before swallowing.", "it"),
    ("Put the ointment on the bandage and the dressing. Change it daily.", "it"),
]
REFERENCE_U = [
    ("Take it before bed.", "it"),
    ("Use it twice daily.", "it"),
    ("Swallow them with water.", "them"),
    ("Keep this away from children.", "this"),
    ("Shake it well before use.", "it"),
    ("Apply that after showering.", "that"),
    ("Do not share them with others.", "them"),
    ("Store it in the fridge.", "it"),
]
CLEAR = [
    ("Use the cream before bed.", "Benchmark example: explicit timing anchor."),
    ("Apply the cream twice daily.", "Benchmark example: explicit frequency."),
    ("Take one tablet every 8 hours.", "Explicit quantity and interval (synthetic wording exercise, not clinical advice)."),
    ("Take two tablets with water after breakfast.", "Explicit quantity and timing."),
    ("Apply a pea-sized amount to the affected area.", "'pea-sized' is treated as a concrete measure."),
    ("Put one drop in the left eye twice daily.", "Singular body part, explicit quantity and frequency."),
    ("Take the tablet at 8 pm.", "Explicit clock time."),
    ("Apply the cream to the rash. Use it before bed.", "'it' has one product antecedent (the cream); 'rash' is a body location."),
    ("Take the capsule with water. Swallow it whole.", "Single product antecedent."),
    ("Use the inhaler. Shake it before each use.", "Single product antecedent."),
    ("Apply the ointment once a day in the morning.", "Explicit frequency and timing."),
    ("Take the syrup three times a day.", "Explicit frequency."),
    ("Take the tablets with food. Swallow them whole.", "Plural pronoun with one plural antecedent."),
    ("Apply the cream and the gel. Use them at bedtime.", "'them' refers to the coordinated pair (both products)."),
    ("Repeat the spray two hours later.", "'later' is anchored by an explicit duration."),
    ("Take one tablet in the morning and one in the evening.", "Explicit quantities and timing."),
    ("Apply enough cream to cover the affected area.", "'enough' is given a functional criterion."),
    ("Drink a full glass of water with the tablet.", "Concrete measure."),
    ("Use the drops every 6 hours.", "Explicit interval."),
    ("Apply the lotion every morning after showering.", "Explicit frequency and timing."),
    ("Take the tablet after dinner.", "Timing anchor."),
    ("Apply the cream daily for seven days.", "Explicit frequency and duration."),
    ("Take one capsule at bedtime.", "Explicit quantity and timing."),
    ("Use two puffs of the inhaler in the morning.", "Explicit quantity and timing."),
    ("Apply a pea-sized amount of the gel to each knee twice daily.", "Distribution marked with 'each'."),
    ("Take the tablet one hour before meals.", "Explicit timing relative to an event."),
    ("Apply the gel to the left knee every 12 hours.", "Explicit location and interval."),
    ("Rinse your mouth with 10 ml of mouthwash twice a day.", "Explicit amount and frequency."),
    ("Do not take the tablet after 9 pm.", "Explicit time limit."),
    ("Wait two hours, then apply the cream again.", "Explicit wait; 'then' is not a vague timing word."),
    ("Take the medicine on Monday, Wednesday, and Friday.", "Explicit days."),
    ("Place the patch on clean skin and replace it every 24 hours.", "'it' has one product antecedent (the patch)."),
    ("Keep the cream in the fridge.", "Storage instruction without vague terms."),
    ("Take one tablet. Do not chew it.", "Single product antecedent."),
    ("Call the clinic if the symptoms last more than three days.", "Explicit threshold."),
    ("Take the tablet with a glass of water.", "Concrete measure."),
    ("Apply the cream to the affected area after washing.", "Timing anchor."),
    ("Use one patch per day.", "Explicit quantity and frequency."),
    ("Stop taking the tablets after seven days.", "Explicit duration."),
    ("Apply the cream to your face. Avoid getting it in your eyes.", "'it' has one product antecedent; 'face' is a body part."),
    ("Take the capsule and the tablet together with water.", "No pronoun, explicit combination."),
    ("Take one tablet in the morning. Take the capsule at night.", "Explicit quantity and timing."),
    ("Use the spray once every morning.", "Explicit frequency."),
    ("Apply two drops to each eye twice daily.", "Distribution marked with 'each'."),
    ("Use the nasal spray in each nostril once a day.", "Distribution marked with 'each'."),
    ("Take the tablet every second day.", "Explicit interval."),
    ("Apply the cream to your hands. Wash them after applying.", "Plural pronoun refers to body part ('hands'), not a product."),
    ("Take this tablet with food.", "'this' is a determiner, not a pronoun."),
    ("Apply that cream twice daily.", "'that' is a determiner, not a pronoun."),
    ("Take the tablet with some water after dinner.", "'some water' is not a medication quantity."),
    ("Take one tablet every 6 hours as needed.", "'as needed' is bounded by an explicit interval."),
]


def build() -> pd.DataFrame:
    rows = []

    def add(items, label, amb_type, default_note):
        for it in items:
            instr, phrase = it[0], it[1]
            expl = it[2] if len(it) > 2 and it[2] else None
            note = it[3] if len(it) > 3 and it[3] else default_note
            rows.append({
                "instruction": instr, "label": label, "ambiguity_type": amb_type,
                "phenomenon": LABEL_TO_PHENOMENON[label], "ambiguous_phrase": phrase,
                "ambiguity_explanation": expl or template_explanation(amb_type, label, phrase),
                "expected_clarification": template_clarification(amb_type), "annotation_notes": note})

    u, a = "Underspecified", "Ambiguous"
    add(TEMPORAL_U, u, "Temporal", "Vague timing; one general meaning but the time is missing.")
    add(TEMPORAL_A, a, "Temporal", "Two or more reasonable readings of the time expression.")
    add(FREQUENCY_U, u, "Frequency", "Vague frequency; one general meaning but the interval is missing.")
    add(FREQUENCY_A, a, "Frequency", "Conventional term with two common meanings.")
    add(QUANTITY_U, u, "Quantity", "Vague quantity; one general meaning but the amount is missing.")
    add(QUANTITY_A, a, "Quantity", "Distribution of the amount over several targets is unclear.")
    add(REFERENCE_A, a, "Reference", "Pronoun has two or more plausible product antecedents.")
    add(REFERENCE_U, u, "Reference", "Pronoun has no antecedent in the instruction; referent is missing.")
    for instr, note in CLEAR:
        rows.append({"instruction": instr, "label": "Clear", "ambiguity_type": "None", "phenomenon": "Clear",
                     "ambiguous_phrase": "", "ambiguity_explanation": template_explanation("None", "Clear", None),
                     "expected_clarification": "", "annotation_notes": note})
    df = pd.DataFrame(rows)
    df.insert(0, "id", [f"HIAD-{i:03d}" for i in range(1, len(df) + 1)])
    return df[DATASET_COLUMNS]


if __name__ == "__main__":
    df = build()
    df.to_csv(DATASET_PATH, index=False)
    print(f"Wrote {len(df)} rows to {DATASET_PATH}")
    print(df.groupby(["ambiguity_type", "label"]).size())
