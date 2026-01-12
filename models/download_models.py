"""
Download models to models/ directory
Run this script before building Docker image
"""
import os
import warnings
from pathlib import Path

# Suppress tokenizer warnings during download
warnings.filterwarnings("ignore", message=".*incorrect regex pattern.*")
warnings.filterwarnings("ignore", message=".*fix_mistral_regex.*")
warnings.filterwarnings("ignore", message=".*Local file sizes do not match.*")

# Models directory - this script is inside models/
MODELS_DIR = Path(__file__).parent

# Set HuggingFace cache to D: drive to avoid C: drive space issues
HF_CACHE_DIR = MODELS_DIR / ".hf_cache"
os.environ["HF_HOME"] = str(HF_CACHE_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_DIR)
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"


def download_dense_model():
    """Download Vietnamese Embedding model"""
    from sentence_transformers import SentenceTransformer

    model_path = MODELS_DIR / "Vietnamese_Embedding"
    if model_path.exists():
        print(f"Dense model already exists at {model_path}")
        # Re-download to fix tokenizer issues
        print("Re-downloading to ensure latest version...")
        import shutil
        shutil.rmtree(model_path)

    print("Downloading Vietnamese_Embedding model...")
    model = SentenceTransformer(
        "AITeamVN/Vietnamese_Embedding",
        cache_folder=str(HF_CACHE_DIR),
        trust_remote_code=True  # Allow custom tokenizer code
    )
    model.save(str(model_path))
    print(f"Dense model saved to {model_path}")


def download_onnx_model():
    """Download Vietnamese Embedding ONNX model from HuggingFace.

    ONNX model loads 3-5x faster than PyTorch model.
    Files are in onnx/ subfolder of AITeamVN/Vietnamese_Embedding repo.
    """
    from huggingface_hub import hf_hub_download

    onnx_path = MODELS_DIR / "Vietnamese_Embedding_ONNX"

    if onnx_path.exists():
        # Check if ONNX model files exist
        if (onnx_path / "model.onnx").exists():
            print(f"ONNX model already exists at {onnx_path}")
            return
        else:
            print("ONNX folder exists but incomplete, re-downloading...")
            import shutil
            shutil.rmtree(onnx_path)

    onnx_path.mkdir(parents=True, exist_ok=True)

    print("Downloading Vietnamese_Embedding ONNX model...")

    # Files in onnx/ subfolder
    onnx_files = [
        "onnx/config.json",
        "onnx/model.onnx",
        "onnx/model.onnx_data",
        "onnx/special_tokens_map.json",
        "onnx/tokenizer.json",
        "onnx/tokenizer_config.json",
    ]

    for file_path in onnx_files:
        filename = file_path.split("/")[-1]
        print(f"  Downloading {filename}...")
        downloaded_path = hf_hub_download(
            repo_id="AITeamVN/Vietnamese_Embedding",
            filename=file_path,
            cache_dir=str(HF_CACHE_DIR),
            local_dir=str(onnx_path),
            local_dir_use_symlinks=False,
        )
        print(f"    -> {downloaded_path}")

    # Move files from onnx/ subfolder to root
    onnx_subfolder = onnx_path / "onnx"
    if onnx_subfolder.exists():
        import shutil
        for f in onnx_subfolder.iterdir():
            shutil.move(str(f), str(onnx_path / f.name))
        onnx_subfolder.rmdir()

    print(f"ONNX model saved to {onnx_path}")
    print(f"ONNX model size: {get_dir_size(onnx_path):.2f} MB")


def download_sparse_model(force_redownload: bool = False):
    """Download BM25 sparse model"""
    from fastembed import SparseTextEmbedding
    import shutil

    cache_dir = MODELS_DIR / "cache"

    # Clear cache if force re-download to fix file size mismatch
    if force_redownload and cache_dir.exists():
        print("Clearing sparse model cache for fresh download...")
        shutil.rmtree(cache_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading BM25 sparse model...")
    model = SparseTextEmbedding(model_name="Qdrant/bm25", cache_dir=str(cache_dir))
    # Run a test to ensure model is fully downloaded
    list(model.embed(["test"]))
    print(f"Sparse model cached at {cache_dir}")


def cleanup_cache():
    """Remove HuggingFace cache to save space"""
    import shutil

    if HF_CACHE_DIR.exists():
        cache_size = get_dir_size(HF_CACHE_DIR)
        print(f"Cleaning up HuggingFace cache ({cache_size:.2f} MB)...")
        shutil.rmtree(HF_CACHE_DIR)
        print("Cache cleaned!")


def main():
    """Download all models"""
    import argparse

    parser = argparse.ArgumentParser(description="Download models for AI Buddy")
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-download all models (fixes file size mismatch issues)"
    )
    args = parser.parse_args()

    print(f"Models directory: {MODELS_DIR}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if args.force:
        print("Force re-download mode enabled")

    download_dense_model()
    download_onnx_model()  # Download ONNX for faster loading
    download_sparse_model(force_redownload=args.force)

    # Clean up cache after downloading
    cleanup_cache()

    print("\nAll models downloaded successfully!")
    print(f"Total size: {get_dir_size(MODELS_DIR):.2f} MB")


def get_dir_size(path: Path) -> float:
    """Get directory size in MB"""
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total / (1024 * 1024)


if __name__ == "__main__":
    main()
