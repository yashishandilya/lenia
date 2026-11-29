import sys
from aqua_demo import main

if __name__ == "__main__":
    sys.argv.extend(["--output", "output/multi-ker.mp4", "--view", "mono"])
    main()
