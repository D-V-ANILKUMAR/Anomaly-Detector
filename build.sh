#!/usr/bin/env bash
# Exit on error
set -o errexit

# Install python dependencies
pip install -r requirements.txt

# Create symlinks to the persistent disk so uploads and results are not lost on deploy
# Render will mount the persistent disk to /var/data
mkdir -p /var/data/uploads
mkdir -p /var/data/results

# Remove the empty directories in the repo and replace with symlinks
rm -rf static/uploads
rm -rf static/results

ln -s /var/data/uploads static/uploads
ln -s /var/data/results static/results
