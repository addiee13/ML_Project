#!/usr/bin/env python3
"""Run Project 1 (Spam Detection) and Project 2 (Dry Bean Clustering) end-to-end."""

import os
import sys
import subprocess
import time

def main():
    start_time = time.time()
    print("Starting ML project pipelines...")

    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)

    # Project 1: Spam Email Detection
    print("\n[1/2] Running Project 1: Spam Email Detection...")
    spam_script = os.path.join("src", "spam_detection", "train_predict.py")
    if os.path.exists(spam_script):
        subprocess.run([sys.executable, spam_script], check=True)
        print("Project 1 completed.")
    else:
        print(f"Error: {spam_script} not found.")
        sys.exit(1)

    # Project 2: Dry Bean Clustering
    print("\n[2/2] Running Project 2: Dry Bean Clustering...")
    bean_script = os.path.join("src", "dry_bean", "run_dry_bean.py")
    if os.path.exists(bean_script):
        subprocess.run([sys.executable, bean_script], check=True)
        print("Project 2 completed.")
    else:
        print(f"Error: {bean_script} not found.")
        sys.exit(1)

    elapsed = time.time() - start_time
    print(f"\nAll pipelines finished in {elapsed:.2f}s.")

if __name__ == "__main__":
    main()
