import argparse
import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

models_dict = {
    'dt1': DecisionTreeClassifier(criterion='gini', max_depth=2, splitter='best', random_state=0),
    'dt2': DecisionTreeClassifier(criterion='gini', max_depth=8, splitter='best', random_state=0),
    'dt3': DecisionTreeClassifier(criterion='entropy', max_depth=9, splitter='random', random_state=0),
    'rf1': RandomForestClassifier(criterion='entropy', max_depth=50, max_features='log2', n_estimators=100, random_state=0),
    'rf2': RandomForestClassifier(criterion='gini', max_depth=1, max_features=None, n_estimators=11, random_state=0),
    'rf3': RandomForestClassifier(criterion='entropy', max_depth=38, max_features='sqrt', n_estimators=27, random_state=0)
}
def parse_args():
    
    parser = argparse.ArgumentParser(description='Script to train sklearn tree models on provided datasets.')

    # Arguments
    parser.add_argument('-t', '--train_data', help='path to training data', type=str, default='train_data.npz')
    parser.add_argument('-v', '--val_data', help='path to validation data', type=str, default='val_data.npz')
    parser.add_argument('-m', '--model', help='model type', type=str, default='dt1', choices=models_dict.keys())
    parser.add_argument('-o', '--output_path', help='path to output model', type=str, default='model.joblib')

    args = parser.parse_args()
    
    return args

def main(args):

    train_data_path = args.train_data
    val_data_path = args.val_data
    model_key = args.model
    output_path = args.output_path

    # Load data
    train_data = np.load(train_data_path, allow_pickle=False)
    val_data = np.load(val_data_path, allow_pickle=False)

    Xtrain = train_data['X']
    ytrain = train_data['y']
    Xval = val_data['X']
    yval = val_data['y']

    print(f'Training: {model_key}')

    # Initialize model
    clf = models_dict[model_key]

    # Train model
    clf.fit(Xtrain, ytrain)

    # Evaluate model
    train_acc = accuracy_score(ytrain, clf.predict(Xtrain))
    test_acc = accuracy_score(yval, clf.predict(Xval))

    print(f'Train acc: {train_acc:.4f} | Test acc: {test_acc:.4f}')

    # Save model
    joblib.dump(clf, output_path)
    print(f'Model saved to {output_path}')

if __name__ == "__main__":

    args = parse_args()

    main(args)