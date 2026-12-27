# Link prediction on a citation graph

Can a program tell which connections are missing from a graph? This project hides 10% of the links of the Cora citation graph and compares three families of methods at finding them again.

Made by a team of two for the Graph Technologies course at Harokopio University of Athens (September 2026).

## Results

The test set has 506 hidden links and 506 random pairs that are not linked. 1.0 is perfect, and 0.5 is a guess.

| Method | ROC-AUC | AUPRC |
|---|---|---|
| Common neighbors | 0.7587 | 0.7519 |
| Jaccard | 0.7587 | 0.7566 |
| Adamic-Adar | 0.7598 | 0.7567 |
| Resource allocation | 0.7597 | 0.7566 |
| Rooted PageRank | 0.9472 | 0.9535 |
| Symmetric rooted PageRank | 0.9549 | **0.9620** |
| Node2Vec + neural network | 0.9443 | 0.9477 |
| Graph neural network (GCN) | **0.9589** | 0.9542 |

The simple methods only look at shared neighbors. The better ones also follow longer paths. The graph neural network is also the only one that uses the words of each paper.

We chose the settings by comparing results on this same test set and split, so the numbers of the last four methods are probably a little optimistic.

## What it does

1. Loads Cora through DGL and keeps its largest connected part: 2,485 papers and 5,069 links.
2. Hides 10% of the links without breaking the graph into pieces, and picks the same number of unlinked pairs.
3. Scores the pairs with six formulas, with Node2Vec embeddings and a small neural network, and with a graph convolutional network trained from end to end.
4. Prints one table with all the results.

The [full report](docs/report.html) is in Greek, with the formulas, all the experiments and the sources. Download it and open it in a browser.

## Built with

Python, PyTorch, DGL, NetworkX, node2vec, gensim, scikit-learn.

## How to run

You need **Python 3.10 or 3.11**.

```bash
python -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python link_prediction.py
```

The data set is downloaded the first time. The run takes about a minute and a half on a laptop processor.

## Changes since the coursework version

- `requirements.txt` had no versions, and a new installation no longer started, because DGL does not work with today's PyTorch. The versions are now fixed to a set that works together.
- One printed line called the test results "Training graph".
- Added automatic tests. The methods and the results are the same as in the report.

## Tested

- A new installation from `requirements.txt` on Linux with Python 3.11, and a full run that gave exactly the table above.
- 7 automatic tests: `pip install pytest`, then `python -m pytest`. They check, among other things, that the hidden links are never used for training and that our formulas agree with NetworkX.

## Authors

Alex Aratos and Giannis Tsitas ([JohnyTs2021](https://github.com/JohnyTs2021)).
