# Read all reactions into a dictionary
reactions = {}

with open("all_reactions.txt", "r") as f:
    for line in f:
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            rid, reaction = parts
            reactions[rid] = reaction

# Process pathway files (map1 to map6)
for pathwayID in range(1, 5):

    map_file = f"map/map{pathwayID}.txt"
    output_file = f"reaction_map/reaction_map{pathwayID}.txt"

    with open(map_file, "r") as mf, open(output_file, "w") as out:

        for line in mf:
            line = line.strip()

            if "rn:" in line:
                reactionID = line.split("rn:")[1]

                if reactionID in reactions:
                    out.write(f"{reactionID} {reactions[reactionID]}\n")

print("Files created successfully.")