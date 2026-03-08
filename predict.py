import numpy as np
from train import reaction_fp, model


def predict_set(rxn_smiles):

    fp = reaction_fp(rxn_smiles).reshape(1,-1)

    pred = model.predict(fp)

    return pred[0]

print(predict_set("OC[C@H]1O[C@@H](O)[C@H](O)[C@H](O)[C@H]1O.OP(=O)(O)OP(=O)(O)OP(=O)(O)O >> OC[C@H]1O[C@@H](O)[C@H](O)[C@H](O)[C@H]1OP(=O)(O)O.OP(=O)(O)OP(=O)(O)O"))