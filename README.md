# Network Anomaly Detection with Autoencoders

I built a network anomaly detector that learns what normal traffic looks like and flags anything that does not fit. I compare a **standard autoencoder** with a **denoising autoencoder** on the UNSW-NB15 dataset, using Keras.

## How it works

An autoencoder squeezes each network flow through a narrow bottleneck and then tries to rebuild it. I train it on **normal flows only**, so it learns to rebuild normal traffic well. An attack flow looks different and is rebuilt badly. The **reconstruction error** of a flow is its anomaly score, and a flow above a threshold is flagged as an attack.

The denoising version adds random Gaussian noise to the input during training while the target stays the clean flow. This stops the network from simply copying its input and forces it to learn the real structure of normal traffic. I train four noise levels (0.05, 0.1, 0.2, 0.5) to see how noise strength changes the result.

Architecture for both models: input, 64, 32 (bottleneck), 64, output. Hidden layers use ReLU, the output is linear, and the loss is mean squared error. The only difference between the two models is the noise layer.

## Why the comparison is fair

Both models use the same data split, random seeds, initial weights, threshold rule and metrics. Each model is trained with 3 seeds so I can see how much results vary between runs.

## Dataset

UNSW-NB15, from the University of New South Wales: https://research.unsw.edu.au/projects/unsw-nb15-dataset

Download the two files below and place them in `data/`. They are not included in this repository because of their size.

* `UNSW_NB15_training-set.csv` 
* `UNSW_NB15_testing-set.csv` 

Columns that identify a host or a moment (id, IP addresses, ports, timestamps) and the attack category are removed from the model inputs.

## Project structure

```
network-anomaly-detection/
├── data/                              place the two CSV files here
├── notebooks/
│   ├── 01_standard_autoencoder.ipynb
│   ├── 02_denoising_autoencoder.ipynb
├── outputs/                           created automatically (models, tables, figures)
├── requirements.txt
└── README.md
```

## Setup

```
python -m venv .venv
source .venv/bin/activate        
pip install -r requirements.txt
```

## Run

Run the notebooks in order, using Run All in each one.

1. `01_standard_autoencoder.ipynb` trains and evaluates the standard autoencoder.
2. `02_denoising_autoencoder.ipynb` trains and evaluates the four denoising autoencoders.

Training takes a few minutes per notebook on a laptop CPU. All settings (seeds, noise levels, epochs, threshold) are in the configuration cell. Keep that cell identical in notebooks 01 and 02.

## What each notebook shows

* **01 and 02:** data loading, preprocessing, an architecture diagram, an explanation of the model and its training, results, and a worked example that runs real test flows through the model. A final cell tests a single flow in detail with six graphs.

## Method details

* **Training data:** normal flows from the training file only, split 80/20 into a fitting set and a validation set.
* **Preprocessing:** missing values filled, heavily skewed columns log transformed, numeric columns standardized, categorical columns one-hot encoded. It is fitted on the fitting set only, to avoid leakage.
* **Training:** mini-batches of 256, Adam optimizer, up to 50 epochs, early stopping on validation loss with patience 5.
* **Threshold:** the 95th percentile of reconstruction error on normal validation flows. No attack data and no test data are used to set it.
* **Evaluation:** the separate testing file. An attack is the positive class.

## Metrics

| Metric | Formula | Meaning |
|---|---|---|
| Accuracy | (TP + TN) / all flows | share of flows classified correctly |
| Precision | TP / (TP + FP) | how often an alarm is correct |
| Recall | TP / (TP + FN) | share of real attacks that were caught |
| F1 score | 2 x precision x recall / (precision + recall) | balance of precision and recall |
| False positive rate | FP / (FP + TN) | share of normal flows that raise a false alarm |


## References

* N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," Military Communications and Information Systems Conference (MilCIS), 2015.
* Keras example on training an autoencoder to reconstruct clean data from noisy input: https://keras.io/examples/vision/autoencoder/