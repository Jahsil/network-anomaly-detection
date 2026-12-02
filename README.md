# Network Anomaly Detection Using Autoencoders

## Project summary

This project investigates unsupervised network anomaly detection using autoencoders implemented with TensorFlow/Keras. The model will learn patterns in normal network flows from the UNSW-NB15 dataset. After training, reconstruction error will be used as an anomaly score: flows that are reconstructed poorly may be anomalous or malicious.


## Team members

| Team member | GitHub username |
|---|---|
| Eyouel Kibret | `jahsil` |


## Dataset

We plan to use the **UNSW-NB15** network intrusion dataset.

- Original dataset and downloads: https://research.unsw.edu.au/projects/unsw-nb15-dataset

The initial implementation expects the official training and testing CSV files:
- `UNSW_NB15_training-set.csv`
- `UNSW_NB15_testing-set.csv`


## How to run

Use Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate        

pip install -r requirements.txt
```


```bash
python src/main.py
```
