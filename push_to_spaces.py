from huggingface_hub import HfApi
api = HfApi()

space_id = "bpatni1/wellness-space"
files = ["app.py", "Dockerfile", "requirements.txt"]

for f in files:
    api.upload_file(
        path_or_fileobj=f,
        path_in_repo=f,
        repo_id=space_id,
        repo_type="space"
    )

print("Deployment files pushed to HF Space.")
