#!/bin/bash
cd "$(dirname "$0")" || exit 1

echo "Launching Microplastic Counter..."
if ! python3 -c "import cv2, numpy, sklearn, scipy" >/dev/null 2>&1; then
  echo "Installing required Python packages..."
  python3 -m pip install --user -r requirements.txt
fi

python3 app.py
