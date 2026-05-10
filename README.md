This is the repo for the code of our NeurIPS submission 19043.

### An example script to run the code:

`
CUDA_VISIBLE_DEVICES=CUDA_ID python main_base.py  --dataset mnistandusps --ratio 1 --alpha 4 --seed 40 --lossmode lc1`


### Important files:
- main_base.py: The main implementation of our method.
- data_loader.py: Data processing and loading modules.
- models.py: Backbone neural networks.

### Requirements
```
python==3.8
aif360==0.6.1
h5py==2.10.0
torch==1.12.1
torchvision==0.13.1
numpy==1.20.1
pandas==1.2.4
scikit-learn==1.3.2
scikit-image==0.18.1
pillow==8.2.0
```
