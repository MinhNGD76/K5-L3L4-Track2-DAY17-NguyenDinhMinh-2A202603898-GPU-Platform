"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Works on some Linux setups, breaks on Windows/macOS. Read the error, then fix THIS file
so it works everywhere. Do not change the start method.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

mp.set_start_method("spawn", force=True)


def square(x):
    return x * x


def main():
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(square, range(8))))


# spawn starts a fresh interpreter that RE-IMPORTS this module to find `square`.
# Without this guard every child would run the pool code again on import.
if __name__ == "__main__":
    main()
