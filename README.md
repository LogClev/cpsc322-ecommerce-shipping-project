# E-Commerce Delivery Delay Analysis

**CPSC 322 – Final Project**  
Logan Clevenger & Charlie Ring

## Project Overview

The goal of this project is to explore whether machine learning can effectively predict e-commerce delivery delays based on shipping logistics, product characteristics, and customer information.

We implemented and compared four classifiers: Categorical Naïve Bayes, k-Nearest Neighbors (kNN), Decision Tree, and Random Forest. Our exploratory data analysis, classification methodology, and performance results are documented in our technical report.

Our dataset was sourced from [Kaggle](https://www.kaggle.com/datasets/prachi13/customer-analytics).

## Running the Project

To run the project:

1. Clone the repository and open it in VS Code.
2. Ensure Python and the necessary dependencies are installed.
3. Open `technical_report.ipynb` and select a Python kernel.
4. Run all notebook cells to reproduce our analysis and classification results.

To run our unit tests, execute the following command from the project's root directory:

```
python -m pytest tests/
```

## Project Organization

| File/Directory | Description |
|---|---|
| `input_data/` | Original dataset |
| `output_data/` | Generated output data |
| `mysklearn/` | Classifier implementations, evaluation functions, and supporting utilities |
| `tests/` | Unit tests for our classifier implementations |
| `project_proposal.ipynb` | Initial project proposal and objectives |
| `technical_report.ipynb` | Complete analysis, methodology, results, and conclusions |
| `README.md` | Project overview and instructions |


