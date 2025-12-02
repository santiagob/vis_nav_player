#!/bin/bash

total=5755 # Im cutting the lat images to make it easier to subsample with the current code
samples=150
interval=$(echo "scale=6; ($total-1)/($samples-1)" | bc)

cd data/images_subsample
rm -f ./*.png 
rm -f ./*.jpg

cd ../..

cd data/exploration

for i in $(seq 0 $(($samples-1))); do
    idx=$(printf "%04.0f" $(echo "$i * $interval" | bc))
    cp "image_$idx.png" ./../images_subsample/
done
