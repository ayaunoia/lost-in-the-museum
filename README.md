# Lost in the Museum

Cross-domain image retrieval: match visitor photos of artworks to their HQ gallery images (Hit@3).

- DINOv2 ViT-L/14 (reg4) + CLIP ViT-L/14 features
- synthetic "visitor photo" augmentations (perspective, crop, glare/shadow, blur, low-res, JPEG)
- PCA whitening + contrastive projection head trained on the augmented views, tuned on a held-out proxy split (proxy Hit@3 0.986)

Run `lost-in-the-museum.ipynb` on Kaggle with GPU and internet enabled.
Optional: add an `HF_TOKEN` Kaggle secret for faster model downloads.
Output: `/kaggle/working/submission.csv` — 20,000 rows, 512-d L2-normalized embeddings.
