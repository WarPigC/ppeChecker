import os
from huggingface_hub import HfApi
from ultralytics import YOLO

from huggingface_hub import hf_hub_download

from getToken import getCredentials

# Creds
REPO_ID, HF_TOKEN, MODEL_REPO, EXPORT_NAME = getCredentials()

def main():
    api = HfApi(token=HF_TOKEN)
    
    # 1. Download and Export the specialized PPE model
    print(f"Downloading {MODEL_REPO} and exporting to {EXPORT_NAME}...")
    weights_path = hf_hub_download(repo_id=MODEL_REPO, filename="best.pt")
    model = YOLO(weights_path)
    model.export(format="onnx")
    
    # The exported file is created in the current directory with the same basename as best.pt
    # best.onnx -> rename to ppe_model.onnx
    if os.path.exists("best.onnx"):
        os.rename("best.onnx", EXPORT_NAME)
    elif os.path.exists(weights_path.replace(".pt", ".onnx")):
        os.rename(weights_path.replace(".pt", ".onnx"), EXPORT_NAME)
    
    # Files to upload
    files_to_upload = [
        "app.py",
        "requirements.txt",
        "README.md",
        EXPORT_NAME
    ]
    
    # 2. Upload files
    print(f"Uploading files to Space: {REPO_ID}...")
    for file_path in files_to_upload:
        if os.path.exists(file_path):
            print(f" - Uploading {file_path}...")
            api.upload_file(
                path_or_fileobj=file_path,
                path_in_repo=file_path,
                repo_id=REPO_ID,
                repo_type="space"
            )
        else:
            print(f" ! Warning: {file_path} not found. Skipping.")

    print("\nDeployment complete! You can view your Space at:")
    print(f"https://huggingface.co/spaces/{REPO_ID}")

if __name__ == "__main__":
    main()
