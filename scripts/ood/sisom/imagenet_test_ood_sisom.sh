#!/bin/bash
# sh scripts/ood/sisom/imagenet_test_ood_sisom.sh

# hyperparameters are provided for the torchvision ResNet-50
python scripts/eval_ood_imagenet.py \
   --tvs-pretrained \
   --arch resnet50 \
   --postprocessor sisom \
   --save-score --save-csv
