# ICU-Mortality-Prediction
This machine learning system operates as a patient screening step
after a patient has been in the ICU for 24 hours. The system flags
high risk patients to provide healthcare workers with another layer
of help to identify at risk patients to provide extra care.

## Table of Contents
- [Project Overview](#project-overview)
- [Data & Preprocessing](#data--preprocessing)
- [Cohort & Label](#cohort--label)
- [Features](#features)
- [Design Choices](#design-choices)
- [Model Training & Evaluation](#model-training--evaluation)
- [Results](#results)
- [Limitations & Next Steps](#limitations-and-next-steps)
- [Repo Structure](#repository-structure)
- [System Requirements](#system-requirements)
- [Hardware Requirements](#hardware-requirements)
- [Installation & Setup](#installation--setup)
  - [Repository](#repository)
  - [Postgres 18.6](#postgres-186)
  - [Environment Setup](#environment-setup)
  - [Run System](#run-system)
- [Disclaimer](#disclaimer)

## Project Overview
This project implements a machine learning system using the MIMIC-III Database.
It trains a classification model to provide predictions for in-ICU mortality.
These predictions are meant as an extra level of screening for healthcare professionals,
NOT as a replacement for professional healthcare workers.

## Data & Preprocessing
This project is based on the MIMIC-III Clinical Database Demo.
No data is replicated or uploaded to GitHub. Simply download the .gz zip file and place into the data/ folder.
- Download the dataset: [MIMIC-III Clinical Database Demo](https://physionet.org/content/mimiciii-demo/1.4/)

## Cohort & Label
Cohort:

Because this system is meant to predict in-ICU deaths, only a death during ICU stay (after at least a day of ICU stay) counts as a death.
ICU admissions with early deaths or discharges ARE NOT used in the dataset to avoid easy predictions and data leakage respectively.
ICU admissions with missing labs or vitals ARE included and will be handled in later versions.

Label: 

The MIMIC-III dataset does not come with an in-ICU death flag. This system uses 'icu_expire_flag'.
'icu_expire_flag' is constructed from the provided 'hospital_expire_flag' and
mapping any deaths that are after 24 hours of an ICU intime to 2 hours after an ICU outtime. The 2 interval after
any outtime is to catch any deaths in which the deathtime was not immediately logged. 


## Features

Categorical Features:
- marital_status
- religion
- language
- insurance
- admission_type
- first_careunit
- gender

Labs and Vitals are averaged over all data from 6 hours before ICU intime to 24 hours after.
This is to ensure that any data in the ED-to-ICU window is included and enough data is gathered to be meaningful.

Vitals (averages)
- Heart rate
- Systolic Blood Pressure
- Diastolic Blood Pressure
- Respiratory rate
- Body temperature (Celsius)
- SPO2 (Peripheral Capillary Oxygen Saturation)

Labs (averages)
- Creatinine
- BUN (Blood Urea Nitrogen)
- WBC (White Blood Cell Count)
- Hemoglobin
- Platelets
- Sodium
- Potassium
- Glucose
- Lactate

Other:
- Age (In MIMIC-III, ages above 89 are shifted for privacy. I capped any age above 89 to 91.4, which is standard for this dataset.)

## Design Choices
- All deaths or ICU discharges within 24 hours of ICU stay are not included. This is to AVOID: Sub-24 hours of data being treated as a 24 hour window and providing the model trivial predictions.
- All chart events and labs are averaged from 6 hours before ICU intime and 24 hours after ICU intime. This is to include data within any ED-to-ICU windows and gain a more holistic physiological baseline.
- StratifiedGroupKFold is used instead of a standard split to avoid entity level leakage (same patient in train/test).
- Severity Score:
  - Between SAPSII, SOFA, and OASIS, SAPSII was selected. This is because while OASIS provides a baseline score, it cannot take advantage of all the data in the MIMIC-III (mainly the labs). SOFA was not chosen as it quantifies organ failure, which is less related to my use-case than SAPSII.
  - The 'comorbidity_score' was removed from the sapsii calculation as the comorbidities are calculated from the icd9_codes in diagnoses_icd.csv, which are not available at inference time.

## Model Training & Evaluation
Baseline Model: Logistic Regression
Logistic Regression trains quickly enough to allow many iterations while adjusting the baseline system. It also provides better interpretability in comparison to more complex models.

Framework: Scikit-learn

Primary Metrics: Recall was prioritized to account for the extreme cost of missed positive cases. A missed positive case could lead to a preventable death.

## Results
Current Best Model: XGBoost (Hypertuned)
Accuracy: 0.793
Precision: 0.215
Recall: 0.734
F1: 0.333
PR_AUC: 0.357
ROC_AUC: 0.853
Brier: 0.140

## Limitations and Next Steps
- Add a comparison check between sapsii and my own cohort. Ensure worst-value matching.
- No missingness checks (Add missingness flags as features)
- Adjust tuning such that:
  - Parameters are tuned in order of priority
  - The amount of steps per param is determined by priority
  - The step length is determined by param size
- No interpretability (SHAP)
- Demographic data (language, religion, etc.) are currectly used. Further analysis is needed on a larger dataset.

## Repository Structure
```bash
ICU-Mortality-Prediction/
├── artifacts/
│   ├── logs/
│   ├── metrics/
│   └── models/
├── configs/
│   ├── hyperparameters.yaml
│   ├── general.yaml
│   └── model_selection.yaml
├── data/
├── sql/
│   ├── alter_tables.sql
│   ├── clean_data.sql
│   └── postgres_create_tables.sql
├── src/
│   ├── data/
│   │   ├── data_ingestion
│   │   │   ├── clean_data.py
│   │   │   └── load_data.py
│   │   └── load_processed_data.py
│   ├── models/
│   │   ├── evaluate.py
│   │   ├── get_model_objects.py
│   │   ├── icu_mortality_model_selection.py
│   │   ├── save_model.py
│   │   └── train.py
│   ├── ml_pipeline.py
│   └── sql_pipeline.py
├── third_part_documentation/
│   └── mit-mimic-code/
│       └── license-for-mit-sql
│           └── LICENSE
├── utils/
│   ├── db_config.py
│   ├── directories.py
│   ├── format_dataframe.py
│   ├── get_engine.py
│   ├── logger.py
│   └── read_yaml.py
├── .env.dummy
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## System Requirements
- Python 3.14.7
- Windows 11
- Postgres 18.6

## Hardware Requirements
As this project uses the full MIMIC-III Database, it contains large files (up to 33+ GB in "CHARTEVENTS" when unzipped)
This project also uses a Postgres database - as I wished to learn how to work with realistic databases, instead of running the data ingestion pipeline on csvs directly.
Because of this, this repository can be quite demanding for hardware to run, mainly the data ingestion portion.
The data is loaded in chunks, with a pipe object to prevent data backlogs, but it can still be demanding.
I recommend you have at least:
- ~50 GB free disk space
- ~8 GB RAM
- A relatively new CPU/GPU

For comparison, I've run this program on my laptop several times with success:
- Processor: AMD Ryzen 5 7535HS with Radeon Graphics, 3301 Mhz, 6 Core(s), 12 Logical Processor(s)
- RAM: 8.00 GB
- Disk: 500 GB SSD

If you intend to run this project yourself, it can take a substantial amount of time to execute, mostly due to copying the data (35+ GB total) to Postgres.
On my laptop - with the specs above - it runs in about 65 minutes.
So don't say I didn't warn you, buddy.

*try not to melt your CPU

## Installation & Setup
Containerization with Docker is a planned improvement of this project to avoid manual environment setups.

### Repository
1. Clone the repo using 'git clone https://github.com/Carson-Nordhoff/ICU-Mortality-Prediction.git'
2. Place the zipped MIMIC-III files into the main data folder (ICU-Mortality-Prediction/data)

### Postgres 18.6
1. Go to the [installer](https://www.postgresql.org/download/)
2. Click 'Windows'
3. Click the red 'Download the Installer' text
4. For the row that says '18.6' as the PostgreSQL Version and Windows x86-64, click the download icon.
5. Run 'createdb -U postgres mimic3' in a terminal

### Environment Setup
Once the repo is cloned there will be a file named '.env.dummy'. Rename this to '.env'
Then replace 'yourusername' and 'yourpassword' with said variables you created while installing Postgres 18.6

### Run System
Run these three lines of code in the IDE terminal in succession.
You may not need to run 'cd ICU-Mortality-Prediction' if you are already in the directory:
cd ICU-Mortality-Prediction
pip install -r requirements
python -m src.sql_pipeline
python -m src.ml_pipeline

## Disclaimer
This system is meant as a proof-of-concept and is not intended for clinical use.