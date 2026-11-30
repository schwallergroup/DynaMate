#!/bin/bash
if [ "$#" -lt 3 ]; then
    echo "Usage: $0 input_gro npt_cpt_file log_file [ligand_name]"
    exit 1
fi

GMX='gmx'
INPUT_GRO="$1"
NPT_CPT_FILE="$2"
LOG_FILE="$3"

> $LOG_FILE 

# Optional fourth argument
if [ "$#" -ge 4 ]; then
    LIGNAME="$4"
else
    LIGNAME=""
fi

#------- EDIT MD.MDP FILE ------------

# if no ions are present, update md.mdp such that Water_and_ions group is changed to Water only
# if ligand, Protein Water becomes Protein_ligand Water
if ! grep -q "Cl" index.ndx && ! grep -q "Na" index.ndx; then
    echo "No ions present. Turning Water_and_ions group into Water in mdp files." >> $LOG_FILE 2>&1
    if grep "Water_and_ions" md.mdp; then
        sed -i "s|Water_and_ions|Water|g" md.mdp
        echo "Water_and_ions replaced with Water in md.mdp" >> $LOG
    else
        echo "Water_and_ions line was not found in nvt.mdp." >> $LOG_FILE 2>&1
    fi
fi

#------- PRODUCTION MD ------------
$GMX grompp -f md.mdp -c $INPUT_GRO -t $NPT_CPT_FILE -p topol.top -n index.ndx -o md.tpr >> $LOG_FILE 2>&1
echo "y" | $GMX mdrun -v -deffnm md >> $LOG_FILE 2>&1