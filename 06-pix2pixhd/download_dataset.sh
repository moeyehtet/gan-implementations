#!/bin/bash

echo "Download started..."

URL="https://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz"
DATA_DIR="./data"
TAR_FILE="$DATA_DIR/facades.tar.gz"

mkdir -p "$DATA_DIR"
wget "$URL" -O "$TAR_FILE"
tar -xvf $TAR_FILE -C "$DATA_DIR"
rm "$TAR_FILE"

echo "Successfully downloaded."
