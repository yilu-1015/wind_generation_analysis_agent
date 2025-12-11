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
Large Dataset Requirement (Manual Download Needed)

This project relies on one large geospatial dataset that exceeds GitHub’s 100 MB file-size limit and therefore must be downloaded manually before running the full analysis pipeline.

1. Required File: gdf_cleaned_extreme_events.gpkg

This file contains ~1.5 GB of cleaned NOAA Storm Events polygons used for spatially matching wind plants to extreme weather events.
It includes over 100,000 geospatial features and is essential for the agent’s spatial-join and event-matching steps.

🔗 Download Link (Google Drive)

Please download the dataset from the following link:

👉 https://drive.google.com/file/d/1fwz4CAFxgBmNfGwR3uGc_jUjqXm_yTpL/view?usp=drive_link

2. Where to Place the File

After downloading, move the file into the project’s data/ directory:

data/
    gdf_cleaned_extreme_events.gpkg   ← place here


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
└── gdf_cleaned_extreme_events.gpkg   (*required large dataset*)

3. Why This File is Required

The agent performs a spatial join between:

wind plant coordinates, and

NOAA Storm Event polygons (gdf_cleaned_extreme_events.gpkg)

to determine which plants were affected by which extreme weather events.
Without this file, the prepare_data node will not be able to generate the matched plant–month–event table.

4. Running the Agent After Adding the File

Once the .gpkg file is placed correctly, you can run the agent end-to-end:

uv run notebooks/run_agent.ipynb


This will execute:

data preparation

spatial matching

metric computation

visualization generation

narrative report generation

final review
