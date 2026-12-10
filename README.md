# Student Marks Prediction

My first Machine Learning project. It predicts a student's marks from study hours using Linear Regression.

## Tools
Python, Pandas, Scikit-learn, VS Code

## Files
- `main.py`: trains, tests and evaluates the model
- `students.csv`: small sample dataset (15 rows, made for practice)

## How to run
```
python -m pip install pandas scikit-learn
python main.py
```

## Results
- MAE: 1.19 marks
- R2 score: 0.995

## Limitations
- The data is a tiny practice sample, so the scores don't reflect real-world performance.
- Only study hours are used as input.
- Predictions are limited to the 0-100 range.