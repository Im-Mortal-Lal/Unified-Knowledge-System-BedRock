"""Convenience wrapper so `python scripts/run_eval.py` matches `python -m eval.run_eval`."""

from eval.run_eval import main

if __name__ == "__main__":
    main()
