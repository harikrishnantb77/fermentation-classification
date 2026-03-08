import os
import numpy as np
from openbabel import pybel
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

DATA_DIR = "SMILES"

nBits = 1024


def mol_fp(smiles):

    try:
        mol = pybel.readstring("smi", smiles)
        fp = mol.calcfp("FP2")

        arr = np.zeros(nBits)

        for bit in fp.bits:
            if bit < nBits:
                arr[bit] = 1

        return arr

    except:
        return np.zeros(nBits)



def reaction_fp(rxn):

    react, prod = rxn.split(">>")

    react_fp = np.zeros(nBits)
    prod_fp = np.zeros(nBits)

    for r in react.split("."):
        react_fp += mol_fp(r)

    for p in prod.split("."):
        prod_fp += mol_fp(p)

    return prod_fp - react_fp



X = []
y = []


for set_id in range(1,5):

    file = f"{DATA_DIR}/{set_id}.txt"

    with open(file) as f:

        for line in f:

            parts = line.strip().split(";")

            if len(parts) < 2:
                continue

            rxn = parts[1].strip()

            if ">>" not in rxn:
                continue

            fp = reaction_fp(rxn)

            X.append(fp)
            y.append(set_id)



X = np.array(X)
y = np.array(y)



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20
)


model.fit(X_train, y_train)


pred = model.predict(X_test)


print("Accuracy:", accuracy_score(y_test, pred))