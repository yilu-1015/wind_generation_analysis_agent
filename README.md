# wind_agent

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Agentic analysis of wind generation under extreme weather events.

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         src and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
├── setup.cfg          <- Configuration file for flake8
│
└── src   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes src a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------
# Agentic System for Evaluating Extreme Weather Impacts on US Wind Power Generation

This repository contains an end-to-end **agentic analysis system** designed to evaluate how extreme weather events influence the accuracy of wind generation simulations across U.S. wind plants.  
The system integrates:

- NOAA Storm Events geospatial records  
- Monthly simulated & actual wind generation data  
- Spatial-temporal matching  
- Automated metric computation  
- Visualization generation  
- LLM-based critique and reporting pipeline  

This project was developed as part of **Stanford CEE 322: Data Analytics for Sustainable Systems**.

---

## ⚡ Project Overview

Wind power is highly sensitive to weather variability, and simulation models often fail during extreme conditions.  
This agent answers key questions:

- How much do extreme weather events increase simulation errors?  
- Which event types (blizzard, cold wave, ice storm, hurricane…) cause the largest biases?  
- How does model performance differ between event vs. non-event months?  
- What spatial or seasonal patterns emerge?  
- What improvements can be suggested automatically by an LLM?

The agent performs the full analysis autonomously through a LangGraph workflow, producing figures, metrics, and a narrative report.

---

## 🧠 Agentic System Architecture

The system is implemented as a **LangGraph finite-state pipeline** with the following nodes:

prepare_data → load_data → validate_data → clean_data → compute_metrics
→ reflect_on_metrics (LLM) → improvement_cycle (LLM)
→ generate_visualizations → draft_report (LLM) → final_review (LLM)


Each node performs one specialized task, ensuring modularity, reproducibility, and interpretability.

**System state** includes:

- plant-month-event merged table  
- event-level metrics  
- aggregate relative-error metrics  
- spatial metadata  
- generated visualizations  
- LLM-generated text summaries & critiques  

---

## 📁 Repository Structure

wind_generation_analysis_agent/
├── data/ <- Local datasets (see below for details)
├── docs/ <- Documentation scaffold
├── models/ <- Placeholder for future model assets
├── notebooks/
│ └── run_agent.ipynb <- Execute full agent pipeline
├── references/ <- Papers, manuals, metadata
├── reports/
│ ├── figures/ <- Auto-generated plots
│ ├── wind_extreme_report.txt <- LLM-generated analysis
│ └── wind_extreme_report_with_review.txt
├── src/
│ ├── init.py
│ └── agent_single.py <- Implementation of agentic workflow
├── tests/
│ └── test_data.py <- Basic data tests
├── pyproject.toml
├── uv.lock
├── Makefile
└── README.md


---

## 📦 Required Data

### Files included in the repo

data/
├── simu&actu.xlsx
├── simu&actu_2022.1.xlsx
├── wind_plant_month_events.csv
└── wind_plant_month_events_edge_2022_01.csv


These provide:

- monthly simulated wind generation  
- monthly actual EIA-923 wind generation  
- post-matched plant-month-event tables  

### ⚠️ Required large dataset (NOT included in repo)

GitHub does not allow files >100 MB.  
Please manually download the following:

#### 🔗 **NOAA Storm Events Geospatial Dataset**
`gdf_cleaned_extreme_events.gpkg`  
Download from Google Drive:

👉 **https://drive.google.com/file/d/1fwz4CAFxgBmNfGwR3uGc_jUjqXm_yTpL/view?usp=drive_link**

#### Place it here:
data/gdf_cleaned_extreme_events.gpkg


Your final data folder should look like:

data/
├── external/
├── interim/
├── processed/
├── raw/
├── simu&actu.xlsx
├── simu&actu_2022.1.xlsx
├── wind_plant_month_events.csv
├── wind_plant_month_events_edge_2022_01.csv
└── gdf_cleaned_extreme_events.gpkg (required large dataset)


---

## ▶️ Running the Agent

### 1. Install environment (using uv)

uv sync

### 2. Run the full agent pipeline

uv run notebooks/run_agent.ipynb


This executes:

1. Data preparation  
2. Spatial weather-plant matching  
3. Relative error computation  
4. Event-type aggregation  
5. Visualization creation  
6. LLM-driven critique, improvement suggestions, and final report generation  

---

## 📊 Outputs

Generated outputs appear in:

### **reports/wind_extreme_report.txt**  
Narrative analysis of extreme weather impacts:
- event-level metrics  
- aggregate metrics  
- spatial & seasonal trends  
- model failure conditions  
- recommended improvements  

### **reports/figures/**  
Includes:

- `plants_map_all.png`  
- `plants_map_by_event_type.png`  
- `event_counts_by_type.png`  
- `delta_relative_error_by_event_type.png`  
- `event_vs_baseline_relative_error_by_event_type.png`  
- `aggregate_relative_error_event_vs_nonevent.png`  

---

## 🧪 Example Traces (LangSmith)

A typical full run:

- **Total runtime:** ~300 seconds  
- **Token usage:** ~8k tokens  
- **Heaviest step:** `prepare_data` (spatial join on 100k+ NOAA polygons)  
- **LLM steps:** fast and lightweight (reflection + report generation)  
- **Outputs:** metrics, figures, and narrative report  

This demonstrates robustness of the agent across large data volumes.

---

## ✔️ Evaluation Summary

The agent performs strongly in:

- identifying weather categories with highest simulation bias  
- quantifying relative error gaps between event vs non-event months  
- automatically generating narrative reports and critiques  
- handling large spatial datasets through a reproducible pipeline  

Limitations include:

- inability to model intra-event temporal dynamics (monthly aggregation)  
- limited inference on event duration/magnitude relationships  
- no second-order interaction modeling between multiple co-occurring events  
- missing regionalized analysis (future extension opportunity)  

---
