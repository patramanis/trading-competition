#!/bin/bash
if git ls-files | grep -E '^(utt_bot/)?(browser_data/|logs/|screenshots/|state/)' >/dev/null 2>&1; then
	echo "ERROR: Sensitive runtime artifacts are tracked in git. Remove them from the index before publishing."
	exit 1
fi

pip install -r requirements.txt --break-system-packages
playwright install chromium
mkdir -p state logs screenshots data/historical
echo "Setup complete. Run: python main.py"