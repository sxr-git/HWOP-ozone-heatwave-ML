# Heatwave–ozone analysis over China (2005–2024)

This repository contains Python scripts for the analysis of ozone exceedances during hot–dry, warm–humid and hot–humid heatwave conditions over China. The workflow includes GAM analysis, XGBoost classification, SHAP interpretation and uncertainty and sensitivity analyses.

## Requirements

Python 3.10 or 3.11 is recommended. Install the required packages with:

```bash
pip install -r requirements.txt
```

## Input data

The input NetCDF files are not included. Obtain the datasets from the sources described in the associated manuscript and place the files in the `data/` directory. Update the file paths and variable names in `config.yaml` to match the local data. Check the time coverage, units and heat-flux sign convention before running the analysis.

## Run

From the repository directory, run:

```bash
python run_analysis.py --config config.yaml
```

Use `--show` to display figures during execution:

```bash
python run_analysis.py --config config.yaml --show
```

## Outputs

Figures and model files are saved in the directory specified by `output_dir` in `config.yaml`. Numerical summaries are printed to the console. No input datasets or numerical result tables are generated or distributed by this repository.

## Reproducibility

The analysis period, spatial domain, input files, model settings and optional analyses are specified in `config.yaml`. The scripts should be run with the corresponding input data and settings described in the manuscript and Supplementary Information.

## Citation

Please cite the associated article when using this code. The full reference will be added after publication.
