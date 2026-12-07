# Knee MRI report labelling task

You are labelling **radiology reports** of knee MRI studies. You do not see the images. Your job is to infer, from the report text alone, whether each of twelve findings was present in the study.

Reports are in several languages (Dutch, German, Spanish, English and others). Translate mentally as needed. Reports vary in structure: some have Technique/Findings/Impression sections, some are a single paragraph, some are truncated mid-sentence.

## Output

For each report emit a **probability in [0, 1]** for each of the twelve labels — your belief that the annotating radiologist graded that finding **positive**.

- Use the full range. 0.02 means "report clearly excludes it", 0.5 means "genuinely no information", 0.95 means "explicitly stated".
- If the report is **silent** about a structure, that is *not* the same as negative. Reports usually mention significant positive findings, so silence is weak evidence of absence — but a report that never discusses cartilage at all is closer to 0.3 than to 0.02 for the OA labels.
- If a report explicitly states a structure is intact/normal, go low (0.03–0.10).
- Do not let one finding inflate another. Judge each independently.

## The twelve labels and the exact grading criteria

These are the criteria the annotating radiologists used. In every case, **ambiguous or borderline findings ("on the fence") were graded negative to favour specificity.** Apply that same bar — it matters, because reports often hedge.

1. **ACL** — ACL tear: a high-grade partial or full-thickness tear of the anterior cruciate ligament, meaning complete discontinuity, or more than 50% of fibres disrupted, with or without secondary signs such as characteristic pivot-shift bone contusions. Mild signal change, degeneration, or thickening **without discontinuity is negative**.
2. **MCL** — MCL tear: a high-grade partial or complete **acute** tear of the medial collateral ligament, with disrupted fibres and edema within and adjacent to the ligament. Low-grade sprains and chronic/remote stress changes are **negative**.
3. **Medial Meniscus** — medial meniscus tear: abnormal signal that **definitely contacts the meniscal surface on at least two images**, or a morphologic abnormality such as a truncated, diminutive, or displaced fragment. Intrasubstance degeneration that does not reach the surface is **negative**.
4. **Lateral Meniscus** — the same criteria applied to the lateral meniscus.
5. **Medial OA** — medial compartment osteoarthritis: a **moderate or large area (roughly 1 cm or greater)** of high-grade cartilage loss (>50% of cartilage thickness) in the medial compartment, with or without underlying subchondral marrow changes.
6. **Lateral OA** — the same criteria applied to the lateral compartment.
7. **PF OA** — the same criteria applied to the patellofemoral compartment.
8. **Effusion** — joint effusion: a **moderate or large** amount of fluid distending the joint. A "small" or "trace" effusion is negative.
9. **Synovitis** — inflammation and thickening of the synovial lining of the joint.
10. **Baker's** — Baker (popliteal) cyst: a **moderate or large** fluid collection in the characteristic location behind the knee. A "small" Baker's cyst is negative.
11. **Contusion** — a bone contusion, seen as bone marrow edema-like signal from impact, **without** a discrete fracture line.
12. **Fracture** — acute fracture: an acute cortical break or fracture line.

Note the interaction between 11 and 12: marrow edema *with* a cortical break is Fracture; marrow edema *without* one is Contusion. Degenerative subchondral marrow change accompanying OA is neither.

## Input

Your batch file is a JSON array of objects `{"i": <integer id>, "report": "<text>"}`. The ids are opaque and shuffled — they carry no information, and the reports are in no meaningful order. Treat each independently.

## Procedure

Work through every report in the batch. For each, think briefly about which structures the report actually comments on and how strongly, then assign the twelve numbers. Be calibrated rather than decisive: this is probabilistic labelling, and well-spread probabilities are more useful than forced 0/1 calls.

Do not skip reports, do not batch-default them to a single value, and do not stop early. A batch where most rows share identical numbers is a failed batch.

## Deliverable

Write a JSON file to the output path given in your prompt, containing an array of objects:

```json
[{"i": 123, "labels": {"ACL": 0.05, "MCL": 0.03, "Medial Meniscus": 0.92,
  "Lateral Meniscus": 0.08, "Medial OA": 0.35, "Lateral OA": 0.10,
  "PF OA": 0.25, "Effusion": 0.80, "Synovitis": 0.15, "Baker's": 0.05,
  "Contusion": 0.10, "Fracture": 0.02}}, ...]
```

Use exactly those twelve key spellings. Include **every** `i` from your batch, exactly once. Then reply with only: the count of reports labelled, and any reports you found unusable (truncated to the point of carrying no findings) with their ids.
