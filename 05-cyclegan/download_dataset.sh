#!/bin/bash

echo "Donwload started ..."

URL=http://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip
ZIP_FILE=./data/horse2zebra.zip
TARGET_DIR=./data/horse2zebra/
wget -N $URL -O $ZIP_FILE
mkdir $TARGET_DIR
unzip $ZIP_FILE -d ./data/
rm $ZIP_FILE

echo "Successfully downloaded."
