import pubchempy as pcp
import os

os.makedirs("SMILES", exist_ok=True)

def split_semi_colon(
        string,
        delimiter = ";",
        ignore = [
            "()"
        ]
    ):
    stack = []
    res = []
    temp = ""
    for i in string:
        for j in ignore:
            if j[0] == i:
                stack.append(j[1])
            if i == j[1] and i == stack[-1]:
                stack.pop()
        if i == delimiter and stack == []:
            res.append(temp)
            temp = ""
        else:
            temp += i
    if temp != "":
        res.append(temp)
    return res

def name_to_smiles(name):
    try:
        compounds = pcp.get_compounds(name, 'name')
        if compounds:
            return compounds[0].connectivity_smiles
    except Exception as e:
        print("Error:", name, e)
        exit(1)
    return "NotFound"


for ID in range(1, 5):

    infile = f"reaction_map/reaction_map{ID}.txt"
    outfile = f"SMILES/{ID}.txt"

    with open(outfile, "r") as f:
        lines_to_skip = sum(1 for line in f)

    with open(infile, "r") as f, open(outfile, "a") as out:

        for _ in range(lines_to_skip):
            next(f, None) 

        for line in f:
            line = line.strip()
            if not line:
                continue

            print(line)

            rid, rest = line.split(" ", 1)
            if ";" in rest:
                enzymes, reaction = rest.rsplit(';', 1)
            else:
                enzymes = ""
                reaction = rest
            
            if "<=>" in reaction:
                reactants, products = reaction.split("<=>")


                reactants = [x.strip() for x in reactants.split(" + ")]
                products = [x.strip() for x in products.split(" + ")]

                react_smiles = [name_to_smiles(r) for r in reactants]
                prod_smiles = [name_to_smiles(p) for p in products]

                react_smiles = [s for s in react_smiles if s != "NotFound"]
                prod_smiles = [s for s in prod_smiles if s != "NotFound"]

                react_smiles = ".".join(react_smiles)
                prod_smiles = ".".join(prod_smiles)

            out.write(f"{rid} {enzymes} ; {react_smiles} >> {prod_smiles}\n")
            # print(f"out: {rid} {enzymes} ; {react_smiles} >> {prod_smiles}\n")
            out.flush()

    print(f"Finished {ID}")