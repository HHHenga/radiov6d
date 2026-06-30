set -x
set -e
ROOT=data/shapenet6d
# mkdir $ROOT
# unzip shapenet data
unzip -q shapenet6d.zip -d data
mv ${ROOT}/scenes ${ROOT}/raw_data
mkdir ${ROOT}/raw_data/models

# rename and remove non-necessary files
mv ${ROOT}/raw_data/instance_segmap ${ROOT}/raw_data/mask
rm ${ROOT}/raw_data/*.list
rm ${ROOT}/raw_data/*.pkl

# unzip ShapeNetSem models
unzip -q -j ShapeNetSem.zip ShapeNetSem-backup/models-OBJ/models/* -d ${ROOT}/raw_data/models/ 

# unzip our annotations
unzip -q oryon_data.zip
rm -r "datasets"
rm -r "${ROOT}/templates"