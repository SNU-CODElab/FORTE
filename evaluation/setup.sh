set -euo pipefail

echo "================================================"
echo "Step 1: download datasets"
echo "================================================"

wget -O PDS-H_S1.zip  https://zenodo.org/records/17679383/files/PDS-H_S1.zip?download=1
wget -O PDS-H_S4.zip  https://zenodo.org/records/17679383/files/PDS-H_S4.zip?download=1
wget -O PDS-H_S10.zip  https://zenodo.org/records/17679383/files/PDS-H_S10.zip?download=1
wget -O PDS-H_S20.zip  https://zenodo.org/records/17679383/files/PDS-H_S20.zip?download=1
wget -O KaggleDatasets.zip https://zenodo.org/records/17671604/files/KaggleDataset.zip?download=1
wget -O GitHubDatasets.zip https://zenodo.org/records/17671604/files/GitHubDatasets.zip?download=1
wget -O CostDatasets.zip https://zenodo.org/records/17678609/files/cost_datasets.zip?download=1

echo "================================================"
echo "Step 2: unzip datasets"
echo "================================================"

unzip -o PDS-H_S1.zip -d ./datasets/PDS-H_S1/
unzip -o PDS-H_S10.zip -d ./datasets/PDS-H_S10/
unzip -o PDS-H_S20.zip -d ./datasets/PDS-H_S20/
unzip -o KaggleDatasets.zip -d ./datasets/KaggleDatasets/
unzip -o GitHubDatasets.zip -d ./datasets/GitHubDatasets/
unzip -o CostDatasets.zip -d ./datasets/CostDatasets/

echo "================================================"
echo "Step 3: install dependencies"
echo "================================================"
pip install pyspark[pandas_on_spark]==4.0.0
