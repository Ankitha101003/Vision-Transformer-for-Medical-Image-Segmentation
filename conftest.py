import sys
from pathlib import Path
 
# Add the project root (the folder containing src/) to sys.path
# so that `from src.x import y` works regardless of how pytest is invoked.
root = Path(__file__).parent.resolve()
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
 