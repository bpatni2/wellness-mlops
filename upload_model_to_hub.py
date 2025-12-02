from huggingface_hub import HfApi
api = HfApi()

api.upload_file(
    path_or_fileobj="best_wellness_model.pkl",
    path_in_repo="best_wellness_model.pkl",
    repo_id="bpatni1/wellness-model",
    repo_type="model"
)

print("Model uploaded to HuggingFace model hub.")
