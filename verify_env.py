"""Verify the development environment is correctly set up."""

import sys


def check(label: str, fn):
    try:
        result = fn()
        print(f"  [OK] {label}: {result}")
        return True
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        return False


def main():
    print(f"Python: {sys.version}")
    print()

    ok = True

    print("Core dependencies:")
    ok &= check("PyTorch", lambda: __import__("torch").__version__)
    ok &= check("MPS available", lambda: __import__("torch").backends.mps.is_available())
    ok &= check("NumPy", lambda: __import__("numpy").__version__)
    ok &= check("Pydantic", lambda: __import__("pydantic").__version__)

    print("\nHuggingFace stack:")
    ok &= check("Transformers", lambda: __import__("transformers").__version__)
    ok &= check("HuggingFace Hub", lambda: __import__("huggingface_hub").__version__)
    ok &= check("Accelerate", lambda: __import__("accelerate").__version__)

    print("\nV-JEPA 2 support:")
    ok &= check("VJEPA2Model class", lambda: (
        getattr(__import__("transformers", fromlist=["VJEPA2Model"]), "VJEPA2Model", None)
        or "Not found in this transformers version"
    ))

    print("\nVideo decoding:")
    ok &= check("torchcodec", lambda: __import__("torchcodec").__version__)

    print("\nProject modules:")
    ok &= check("src.models", lambda: __import__("src.models") and "loaded")
    ok &= check("src.ingest", lambda: __import__("src.ingest") and "loaded")
    ok &= check("src.encoder", lambda: __import__("src.encoder") and "loaded")

    print()
    if ok:
        print("All checks passed!")
    else:
        print("Some checks failed. See above for details.")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
