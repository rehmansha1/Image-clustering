import os
import torch
import clip
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans
from collections import Counter

# ----------------------------
# Step 1: Load CLIP
# ----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# ----------------------------
# Step 2: Load all user images
# ----------------------------
folder = "user_images"   # put your images here
embeddings = []
image_files = []

for file in os.listdir(folder):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        image_files.append(file)
        image = preprocess(Image.open(os.path.join(folder, file))).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model.encode_image(image)
        feat /= feat.norm(dim=-1, keepdim=True)  # normalize
        embeddings.append(feat.cpu().numpy())

embeddings = np.vstack(embeddings)
print("Extracted embeddings:", embeddings.shape)  # (n_images, 512)

# ----------------------------
# Step 3: Cluster embeddings
# ----------------------------
n_clusters = 3  # you can change this
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
labels = kmeans.fit_predict(embeddings)

# ----------------------------
# Step 4: Match clusters to text labels using CLIP
# ----------------------------
candidate_labels =[
    "bike"
]

# Encode text labels
text_tokens = clip.tokenize(candidate_labels).to(device)
with torch.no_grad():
    text_features = model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

cluster_themes = {}

for cluster_id in range(n_clusters):
    # get average vector of cluster
    cluster_vec = embeddings[labels == cluster_id].mean(axis=0)
    cluster_vec = torch.tensor(cluster_vec).unsqueeze(0).to(device)
    cluster_vec /= cluster_vec.norm(dim=-1, keepdim=True)

    # cosine similarity
    similarity = (cluster_vec @ text_features.T).squeeze(0).cpu().numpy()
    best_match = candidate_labels[np.argmax(similarity)]
    cluster_themes[cluster_id] = best_match

# ----------------------------
# Step 5: Summarize user interests
# ----------------------------
counts = Counter(labels)

summary_parts = []
for cluster_id, count in counts.items():
    theme = cluster_themes[cluster_id]
    summary_parts.append(f"{count} images of {theme}")

summary = ", ".join(summary_parts)
print("\n📝 User Summary:")
print(f"User mostly saves {summary}.")
