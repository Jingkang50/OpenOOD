#!/bin/bash
# sh scripts/ood/sisom_e/imagenet_test_ood_sisom_e.sh

# hyperparameters are provided for the torchvision ResNet-50
python scripts/eval_ood_imagenet.py \
   --tvs-pretrained \
   --arch resnet50 \
   --postprocessor sisom_e \
   --save-score --save-csv
