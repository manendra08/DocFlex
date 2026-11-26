---
title: Heart Disease, Blood Pressure and Cholesterol
disease: heart
sources: WHO Cardiovascular diseases fact sheet | https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds) ; American Heart Association — Understanding blood pressure readings | https://www.heart.org/en/health-topics/high-blood-pressure/understanding-blood-pressure-readings ; NHLBI Blood cholesterol | https://www.nhlbi.nih.gov/health/blood-cholesterol ; MedlinePlus Cholesterol levels | https://medlineplus.gov/lab-tests/cholesterol-levels/
---

# Heart Disease (Coronary Artery Disease)

## What it is
Coronary artery disease (CAD) happens when fatty plaques build up inside the arteries that supply the heart muscle (atherosclerosis). Narrowed arteries can cause chest pain on exertion (angina); a plaque that ruptures can block an artery completely and cause a heart attack. Cardiovascular diseases are the leading cause of death worldwide, and South Asians tend to develop CAD at a younger age.

## Major risk factors
- High blood pressure, high LDL cholesterol, low HDL cholesterol and high triglycerides.
- Diabetes or prediabetes.
- Smoking or any tobacco use (including chewing tobacco).
- Older age (men above 45, women above 55), male sex, family history of early heart disease.
- Obesity (especially abdominal), physical inactivity, unhealthy diet, high salt intake, excess alcohol, chronic stress and poor sleep.
- Chronic kidney disease.

## Blood pressure categories (adults)
| Category | Systolic (upper) | | Diastolic (lower) |
|---|---|---|---|
| Normal | below 120 | and | below 80 |
| Elevated | 120–129 | and | below 80 |
| Stage 1 hypertension | 130–139 | or | 80–89 |
| Stage 2 hypertension | 140 or higher | or | 90 or higher |
| Hypertensive crisis | above 180 | and/or | above 120 |

A single reading is not a diagnosis; hypertension is confirmed with repeated readings, ideally including home measurements. A reading above 180/120 with chest pain, breathlessness, weakness, vision change or confusion needs emergency care.

## Cholesterol and lipid profile (adults, mg/dL)
- **Total cholesterol:** below 200 desirable; 200–239 borderline high; 240 or higher high.
- **LDL ("bad") cholesterol:** below 100 optimal; 100–129 near optimal; 130–159 borderline high; 160–189 high; 190 or higher very high. People with diabetes or existing heart disease are usually given lower targets.
- **HDL ("good") cholesterol:** below 40 (men) or below 50 (women) is a risk factor; 60 or higher is protective.
- **Triglycerides:** below 150 normal; 150–199 borderline high; 200–499 high; 500 or higher very high (also a pancreatitis risk).
- **Total cholesterol/HDL ratio:** lower is better; above about 5 suggests higher risk.

## Chest pain types used by the heart model
- **Typical angina (TA):** pressure-like discomfort behind the breastbone, brought on by exertion or emotional stress, and relieved by rest or nitroglycerin — all three features present.
- **Atypical angina (ATA):** two of those three features.
- **Non-anginal pain (NAP):** one or none of the features; often from muscles, acid reflux or other causes.
- **Asymptomatic (ASY):** no chest pain. In the training data many people with confirmed disease had no chest pain, which is why "asymptomatic" can increase the model's risk estimate — silent ischaemia is common, especially in people with diabetes.

## Other heart-model inputs
- **Resting blood pressure:** the systolic (upper) number.
- **Cholesterol:** total serum cholesterol. In the training data, some hospitals recorded missing cholesterol as 0, so the model has learned some odd patterns for cholesterol; interpret its contribution cautiously.
- **Fasting blood sugar above 120 mg/dL:** a marker of diabetes or impaired glucose control.
- **Resting ECG, maximum heart rate, exercise-induced angina, ST depression (oldpeak) and ST slope:** these come from an ECG and a treadmill (exercise stress) test — see the ECG and stress test guide.

## Warning signs of a heart attack — call emergency services (112 / 108 in India)
Chest pain, pressure or tightness lasting more than a few minutes or coming back; pain spreading to the arm, jaw, neck or back; breathlessness; cold sweat; nausea; light-headedness. Women, older adults and people with diabetes may have milder or unusual symptoms such as unexplained fatigue or breathlessness.

## Prevention and management (discuss with a doctor)
- Stop all tobacco; limit alcohol.
- Eat more vegetables, fruits, whole grains, pulses and nuts; reduce salt (WHO advises below 5 g per day), trans fats, fried foods and red/processed meat.
- At least 150 minutes per week of moderate activity such as brisk walking.
- Keep weight, blood pressure, blood sugar and cholesterol in target ranges; take prescribed medicines (for example statins or blood-pressure tablets) regularly and do not stop them without advice.
