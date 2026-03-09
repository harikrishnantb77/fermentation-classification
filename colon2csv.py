import csv
import os

# loop through ID files
for ID in range(1, 5):

    input_file = f"SMILES/{ID}.txt"
    output_file = f"SMILES-csv/{ID}.csv"

    rows = []

    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # split RID and rest
            parts = line.split(" ", 1)
            RID = parts[0]
            rest = parts[1]

            # split catalysts and reaction
            if ";" in rest:
                catalysts_part, reaction = rest.split(";", 1)
                catalysts = [c.strip() for c in catalysts_part.split(",") if c.strip()]
            else:
                catalysts = []
                reaction = rest

            reaction = reaction.strip()

            # split reactants and products
            if ">>" in reaction:
                reactant_part, product_part = reaction.split(">>")
            else:
                continue

            reactants = [r.strip() for r in reactant_part.split(".") if r.strip()]
            products = [p.strip() for p in product_part.split(".") if p.strip()]

            rows.append([
                RID,
                " | ".join(catalysts),
                ".".join(reactants),
                ".".join(products)
            ])

    # write CSV
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["RID", "Add-ons", "Reactants", "Products"])
        writer.writerows(rows)

    print(f"{output_file} created")