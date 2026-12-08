import kagglehub
import os 


# Download latest version
path = kagglehub.dataset_download("camnugent/california-housing-prices")

print("Path to dataset files:", path)
print("Files in dataset Folder:")
print(os.listdir(path))