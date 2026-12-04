from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = ROOT_DIR / "data"

ADMISSIONS = RAW_DATA_DIR / "ADMISSIONS.csv.gz"
PATIENTS = RAW_DATA_DIR / "PATIENTS.csv.gz"
ICUSTAYS = RAW_DATA_DIR / "ICUSTAYS.csv.gz"
CHARTEVENTS = RAW_DATA_DIR / "CHARTEVENTS.csv.gz"
LABEVENTS = RAW_DATA_DIR / "LABEVENTS.csv.gz"
OUTPUTEVENTS = RAW_DATA_DIR / "OUTPUTEVENTS.csv.gz"
SERVICES = RAW_DATA_DIR / "SERVICES.csv.gz"
PROCEDURE_EVENTS = RAW_DATA_DIR / "PROCEDUREEVENTS_MV.csv.gz"
DIAGNOSES_ICD = RAW_DATA_DIR / "DIAGNOSES_ICD.csv.gz"

CSV_DIRS = [
    ADMISSIONS,
    PATIENTS,
    ICUSTAYS,
    CHARTEVENTS,
    LABEVENTS,
    OUTPUTEVENTS,
    SERVICES,
    PROCEDURE_EVENTS,
    DIAGNOSES_ICD
]

SQL_DIR = ROOT_DIR / "sql"
MIT_SQL_DIR = SQL_DIR / "mit_code"

ALTER_TABLES = SQL_DIR / "alter_tables.sql"
CLEAN_DATA = SQL_DIR / "clean_data.sql"

CREATE_TABLES = MIT_SQL_DIR / "postgres_create_tables.sql"

BLOOD_GAS_FD = MIT_SQL_DIR / "blood_gas_first_day.sql"
BLOOD_GAS_ARTERIAL_FD = MIT_SQL_DIR / "blood_gas_first_day_arterial.sql"
GCS_FD = MIT_SQL_DIR / "gcs_first_day.sql"
LABS_FD = MIT_SQL_DIR / "labs_first_day.sql"
URINE_FD = MIT_SQL_DIR / "urine_output_first_day.sql"
VENTILATION_DURS = MIT_SQL_DIR / "ventilation_durations.sql"
VENTILATION_CLASS = MIT_SQL_DIR / "ventilation_classification.sql"
VENTILATION_FD = MIT_SQL_DIR / "ventilation_first_day.sql"
VITALS_FD = MIT_SQL_DIR / "vitals_first_day.sql"

SAPSII = MIT_SQL_DIR / "sapsii.sql"

FIRST_DAY_SQL = [
    BLOOD_GAS_FD,
    BLOOD_GAS_ARTERIAL_FD,
    GCS_FD,
    LABS_FD,
    URINE_FD,
    VENTILATION_CLASS,
    VENTILATION_DURS,
    VENTILATION_FD,
    VITALS_FD
]


ARTIFACT_DIR = ROOT_DIR / "artifacts"
LOG_DIR = ARTIFACT_DIR / "logs"

ML_PIPELINE_LOG_DIR = LOG_DIR / "ml_pipeline_logs.log"
SQL_PIPELINE_LOG_DIR = LOG_DIR / "sql_pipeline_logs.log"
MODELS_DIR = ARTIFACT_DIR / "models"
METRICS_DIR = ARTIFACT_DIR / "metrics"

TRAINED_MODEL = MODELS_DIR / "trained_model.pkl"

CONFIGS_DIR = ROOT_DIR / "configs"
MODEL_SELECTION_YAML = CONFIGS_DIR / "model_selection.yaml"
HYPERPARAMETER_YAML = CONFIGS_DIR / "hyperparameters.yaml"
GENERAL_CONFIG_YAML = CONFIGS_DIR / "general.yaml"

def ensure_directories():

    for dir in [RAW_DATA_DIR, ARTIFACT_DIR, LOG_DIR, MODELS_DIR, METRICS_DIR]:
        Path(dir).mkdir(parents=True, exist_ok=True)