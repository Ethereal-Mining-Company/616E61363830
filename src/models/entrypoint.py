import os
import sys

def main():
    if len(sys.argv) < 2:
        raise ValueError("Missing mode argument: expected 'train' or 'serve'.")

    mode = sys.argv[1]
    if mode == "train":
        os.execvp("python", ["python", "train.py"])
    elif mode == "serve":
        os.execvp("python", ["python", "serve.py"])
    else:
        raise ValueError(f"Unsupported SageMaker mode: {mode}")

if __name__ == "__main__":
    main()
