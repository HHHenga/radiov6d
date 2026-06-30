## Code
The code will be available after acceptance of the paper.

## Dataset Preparation

### REAL275 (referred to as NOCS)

Download `obj_models.zip`, `gts.zip`, and `real_test.zip` from the [NOCS repository](https://github.com/hughw19/NOCS_CVPR2019).

```bash
bash prepare_nocs.sh
```

### Toyota-Light (TOYL)

```bash
wget https://bop.felk.cvut.cz/media/data/bop_datasets/tyol_models.zip
wget https://bop.felk.cvut.cz/media/data/bop_datasets/tyol_test_bop19.zip
bash prepare_toyl.sh
```

### ShapeNet6D (training)

Download from the [FS6D repository](https://github.com/ethnhe/FS6D-PyTorch) and [ShapeNetSem](https://huggingface.co/datasets/ShapeNet/ShapeNetSem-archive).

```bash
bash prepare_sn6d.sh
```

