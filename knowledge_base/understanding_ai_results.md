---
title: Understanding DocFlex Risk Scores and SHAP Explanations
disease: general
sources: Lundberg & Lee (2017) A Unified Approach to Interpreting Model Predictions | https://arxiv.org/abs/1705.07874 ; SHAP documentation | https://shap.readthedocs.io/ ; UCI ML Repository — Chronic Kidney Disease dataset | https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease ; UCI ML Repository — Indian Liver Patient dataset | https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset
---

# Understanding Your DocFlex Results

## What the risk percentage means
Each DocFlex module is a machine-learning model trained on a published medical dataset. It outputs a probability between 0 % and 100 % that a person with these values belongs to the "disease" group of that dataset. A result of 50 % or more is shown as "risk detected". DocFlex also labels the probability as low (below 30 %), borderline (30–49 %), elevated (50–74 %) or high (75 % and above).

This is a **screening estimate**, not a diagnosis. A high score means "these values resemble patients who had the disease in the training data — please see a doctor"; a low score does not rule a disease out.

## What SHAP explanations show
SHAP (SHapley Additive exPlanations) is a method from cooperative game theory that splits a model's prediction fairly among its input features.
- The **base value** is the model's average output over the training population.
- Each feature gets a **SHAP value**: a positive value pushed this person's risk **up** from the base value; a negative value pushed it **down**.
- Base value + all SHAP values = this person's prediction. Larger absolute SHAP values mean more influence.
- For the Random Forest models (diabetes, heart, liver) SHAP values are in probability units: +0.10 means that feature added about 10 percentage points. For the Logistic Regression kidney model they are in log-odds, so compare their relative sizes rather than reading them as percentages.

SHAP explains **how the model reasoned**, not what causes disease in your body. A feature can raise the model's score because of patterns in the training data even when the doctor would weigh it differently.

## Values taken from a report vs. estimated values
When a report does not contain every input a model needs (for example skin-fold thickness or a treadmill test), DocFlex does not invent a single number. Instead it fills the missing inputs with many real combinations from the training data and averages the result. These inputs are marked "estimated". The **uncertainty** figure shows how much the prediction varies depending on those unknown values — a large uncertainty means you should enter the missing values (if you know them) for a more reliable result.

## Limitations of the training datasets
- **Diabetes:** the Pima Indians Diabetes dataset contains 768 women aged 21 or older of Pima heritage. Results for men and other populations are less certain, and its glucose values come from a 2-hour oral glucose tolerance test.
- **Heart disease:** 918 patients combined from several hospital datasets (Cleveland, Hungary, Switzerland, Long Beach VA, Statlog). Some sites recorded missing cholesterol as zero, so the model's use of cholesterol can be counter-intuitive.
- **Kidney disease:** 400 patients from the UCI Chronic Kidney Disease dataset collected in India; many missing values were filled during preparation.
- **Liver disease:** 583 patients from the Indian Liver Patient Dataset, collected in Andhra Pradesh; about 71 % of records were liver patients, so the model leans towards predicting disease.

Because of these limits, always discuss results — and the underlying lab values — with a qualified doctor.
