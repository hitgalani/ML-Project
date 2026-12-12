# Machine Learning Project

Small, runnable decision-tree examples for learning basic supervised machine learning with student performance data.

> **Learning examples only.** The included datasets are small demonstrations, not validated evidence for real decisions. Dataset sources and redistribution terms are not documented in this repository.

## Features

- Train a pass/fail decision tree using study hours, attendance, homework, and midterm scores.
- Evaluate the first example on a stratified holdout set and compare it with a simple threshold baseline.
- Train and visualize a second decision tree using a small student-results dataset.
- Keep additional student-results and customer-churn CSVs available for future exercises.

## Technology

- Python 3.11+
- pandas 2.2.3
- scikit-learn 1.9.1
- Matplotlib 3.11.2

## Repository structure

```text
ML-Project/
├── 00-College/
│   ├── data/
│   │   ├── Pass-Fail Data.csv
│   │   ├── customer_churn.csv
│   │   ├── demo.csv
│   │   └── students_result.csv
│   ├── reports/                 # generated decision-tree image
│   ├── main.py                  # pass/fail model and evaluation
│   └── main2.py                 # student-results model and visualization
├── tests/                       # script smoke tests
├── .github/workflows/tests.yml  # automated checks
├── requirements.txt
├── LICENSE
└── README.md
```

`main.py` uses `Pass-Fail Data.csv`; `main2.py` uses the smaller `demo.csv`. The `customer_churn.csv` and `students_result.csv` files are currently data assets only and are not loaded by either script.

## Installation

Use Python 3.11 or newer. From PowerShell:

```powershell
git clone https://github.com/hitgalani/ML-Project.git
cd ML-Project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux, create and activate the environment with:

```shell
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Usage

Run either example from the repository root; the scripts also resolve data and report paths relative to their own files:

```shell
python 00-College/main.py
python 00-College/main2.py
```

The first script prints tree rules, holdout accuracy, a prediction for a sample student, and a separately labeled threshold baseline. The second prints its tree rules and sample prediction, displays the tree when a GUI backend is available, and saves `00-College/reports/student_decision_tree.png`.

## Results and screenshot

The first script reports **100% accuracy on its deterministic 20% holdout** for the included 100-row dataset. This small educational dataset is not representative, so the score should not be generalized. The sample student in `main2.py` has 4 study hours and 80% attendance; the included example predicts **Pass**. Neither output should be treated as an assessment of an actual student.

![Decision tree trained on the demo student-results data](00-College/reports/student_decision_tree.png)

Run the automated smoke tests with:

```shell
python -m unittest discover -s tests -v
```

GitHub Actions runs the tests on Python 3.11.12.

## Author and license

Maintained by [Hit Galani](https://github.com/hitgalani).

The project code is licensed under the MIT License. Dataset contents are not covered by that license; confirm each dataset's source and terms before redistribution.

Contributions and learning-focused improvements are welcome.