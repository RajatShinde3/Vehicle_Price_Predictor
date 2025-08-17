#!/usr/bin/env bash
set -e
python -V
echo "Installing requirements..."
pip install -r requirements.txt

echo "Training..."
python train.py --csv vehicles.csv

echo "Predicting example..."
echo '{"name":"Toyota Camry LE","make":"Toyota","model":"Camry","year":2018,"mileage":45000,"fuel":"Gasoline","transmission":"Automatic","body":"Sedan","drivetrain":"Front-wheel Drive"}' > sample.json
python predict.py --json sample.json
