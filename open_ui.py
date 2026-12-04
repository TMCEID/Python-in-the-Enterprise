from pathlib import Path
import sys
from streamlit.web import cli as stcli

if __name__ == "__main__":
    ui_script = Path(__file__).resolve().parent / "ui_test.py"

    sys.argv = [
        "streamlit",
        "run",
        str(ui_script),
        "--server.address=127.0.0.1",
        "--browser.gatherUsageStats=false",
    ]
    sys.exit(stcli.main())