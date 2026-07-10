#! /bin/bash
set -e
echo "downloading SMARD..."
BASE_URL="https://shares01.portal.aau.dk/smard/data/"
SMARD_DIR="data/SMARD"
IDS="2000 2001 2002 2003 2010 2011 2020 2021 2100 2101 2102 2103 2110 2111 2120 2121"
mkdir -p "$SMARD_DIR"
for id in $IDS; do
    if [ -d "$SMARD_DIR/${id}_estimated_ir" ]; then
        echo "Data for ID: $id already exists, skipping download."
        continue
    fi
    echo "Downloading data for ID: $id"
    wget -O "$SMARD_DIR/${id}_estimated_ir.zip" "${BASE_URL}${id}_estimated_ir.zip"
    unzip -o "$SMARD_DIR/${id}_estimated_ir.zip" -d "$SMARD_DIR/${id}_estimated_ir"
    rm "$SMARD_DIR/${id}_estimated_ir.zip"
done

mkdir -p "data/SRIRACHA"
echo "===================="
echo "Downloading SRIRACHA..."
if [ -f "data/SRIRACHA/SRA1-C1.h5" ]; then
    echo "SRIRACHA C1 data already exists, skipping download."
else
    wget -O "data/SRIRACHA/SRA1-C1.h5" "https://depositonce.tu-berlin.de/bitstreams/bfbda52e-4776-4499-a52f-92c01dd0f632/download"
fi

mkdir -p "data/ChurchIR"
echo "===================="
echo "Downloading ChurchIR..."
if [ -d "data/ChurchIR/ChurchIR" ]; then
    echo "ChurchIR data already exists, skipping download."
else
    wget -O "data/ChurchIR/ChurchIR.zip" "https://zenodo.org/records/14901751/files/ChurchIR.zip"
    unzip -o "data/ChurchIR/ChurchIR.zip" -d "data/ChurchIR/"
    rm "data/ChurchIR/ChurchIR.zip"
fi

echo "===================="
echo "===================="
echo "Running simulations..."
echo "===================="
echo "Compact Array"
python -u joint_mc_comp_simulated.py --config configs/joint_compression_compact_array.json
echo "===================="
echo "SMARD 2X0X"
python -u joint_mc_comp_smard.py --config configs/joint_compression_smard_2X0X.json
echo "===================="
echo "SRIRACHA C1"
python -u joint_mc_comp_sriracha.py --config configs/joint_compression_sriracha_C1.json
echo "===================="
echo "ChurchIR"
python -u joint_mc_comp_churchir.py --config configs/joint_compression_churchir_HO.json
echo "===================="
echo "DONE"