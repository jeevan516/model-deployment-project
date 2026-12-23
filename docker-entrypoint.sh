#!/bin/sh
# Train the model on first start if none is mounted, then serve it.
set -e
python -m src.prepare_model
exec uvicorn app.main:app --host 0.0.0.0 --port 8000
