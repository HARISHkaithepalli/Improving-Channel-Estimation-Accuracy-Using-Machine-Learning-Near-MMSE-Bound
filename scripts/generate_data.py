import os
import sys
import subprocess

def main():
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    root_script = os.path.join(proj_root, "generate-data.py")
    if not os.path.exists(root_script):
        print(f"Error: root script not found: {root_script}", file=sys.stderr)
        sys.exit(1)
    cmd = [sys.executable, root_script] + sys.argv[1:]
    rc = subprocess.call(cmd)
    sys.exit(rc)

if __name__ == "__main__":
    main()