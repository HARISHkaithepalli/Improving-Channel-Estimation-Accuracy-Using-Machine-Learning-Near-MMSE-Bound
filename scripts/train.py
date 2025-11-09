import os
import sys
import subprocess
from pathlib import Path

def main():
    # Get absolute paths
    proj_root = Path(__file__).parent.parent.absolute()
    root_script = proj_root / "train-script.py"
    
    if not root_script.exists():
        print(f"Error: root script not found: {root_script}", file=sys.stderr)
        sys.exit(1)

    # Set PYTHONPATH to include project root
    env = os.environ.copy()
    if 'PYTHONPATH' in env:
        env['PYTHONPATH'] = f"{proj_root};{env['PYTHONPATH']}"
    else:
        env['PYTHONPATH'] = str(proj_root)

    # Run the script with updated environment
    cmd = [sys.executable, str(root_script)] + sys.argv[1:]
    rc = subprocess.call(cmd, env=env)
    sys.exit(rc)

if __name__ == "__main__":
    main()