# Generator Model for Texture Datasets with Repeatable Patterns from a Single Sample Applied to the Tiles of Belém, Pará

Repository containing source code developed during the research 'Generator Model for Texture Datasets with Repeatable Patterns from a Single Sample Applied to the Tiles of Belém, Pará', submitted to the Graduate Program in Computer Science at the Federal University of Pará (UFPA) as a requirement for the PhD degree in Computer Science.

## Bag of Visual Words

To create a Bag of Visual Words from the BDPE-1 dataset, run the following commands:
```bash
python create_bag.py -d data/BDPE-1/training -b models/bdpe-1-bag.pkl -n 500
```

To build histograms for the training and testing sets, run:

```bash
python build_histogram.py -d data/BDPE-1/training -b models/bdpe-1-bag.pkl -o data/BDPE-1-treino-hist.npz
```

```bash
python build_histogram.py -d data/BDPE-1/test -b models/bdpe-1-bag.pkl -o data/BDPE-1-teste-hist.npz
```

To training the decision tree and random forest models, run:

```bash
python train_tree.py -t data/BDPE-1-treino-hist.npz -v data/BDPE-1-teste-hist.npz -m dt3 -o models/bdpe-1-dt3-model.pkl
```

```bash
python train_tree.py -t data/BDPE-1-treino-hist.npz -v data/BDPE-1-teste-hist.npz -m rf3 -o models/bdpe-1-rf3-model.pkl
```

# Siamese Network

To train a Siamese Network on the BDPI dataset, run the following command:
```bash
python train_siamese.py -t data/BDPI/treino -v data/BDPI/teste -s 225 -c 7 -e 50 -b 32 -s 128
```