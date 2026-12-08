# HousePricePrediction

A linear regression model that predicts housing prices.

## Overview

HousePricePrediction reads housing data from a CSV file, cleans and encodes it, scales the features and fits a linear regression model with scikit-learn, then scores it with R squared.

## Features

- Maps yes/no fields such as mainroad and guestroom to numbers
- Converts furnishing status to a numeric value and drops irrelevant columns
- Train and test split with standard scaling
- Linear regression evaluated with the R squared score

## Tech Stack

- **Language:** Python
- **Framework:** scikit-learn
- **Tools:** Pandas, NumPy, Matplotlib

## Architecture

One script, `main.py`, that runs the whole pipeline: load, clean, encode, split, scale, fit and evaluate.

## Getting Started

### Prerequisites

- Python 3
- pandas, numpy, scikit-learn
- A housing CSV file

### Installation

```sh
git clone https://github.com/aprameyak/HousePricePrediction.git
cd HousePricePrediction
pip install pandas numpy scikit-learn
```

### Usage

```sh
python main.py
```

## License

MIT. See [LICENSE](LICENSE).
