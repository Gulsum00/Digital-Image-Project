# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 12:38:54 2025

@author: kurta
"""

#               DIGITAL IMAGE MIDTERM PROJECT
import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

#1) Reading The My Dataset Folder

dataset_path = "My Dataset"  # The name of the Dataset folder
image_paths = []
labels = []

# Automatically scan each class inside the folder
for class_name in os.listdir(dataset_path):
    class_folder = os.path.join(dataset_path, class_name)

    if os.path.isdir(class_folder):
        for filename in os.listdir(class_folder):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                image_paths.append(os.path.join(class_folder, filename))
                labels.append(class_name)

print("Total images:", len(image_paths))
print("Classes:", set(labels))

# 2) GLCM + Bonus Feature Calculation Functions

# Directions (0°, 45°, 90°, 135°)
angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]

# GLCM-Based Features
def extract_glcm_features(gray):
    features = []

    glcm = graycomatrix(gray,
                        distances=[1],
                        angles=angles,
                        levels=256,
                        symmetric=True,
                        normed=True)

    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]

    # 6 mandatory features × 4 angles
    for p in props:
        values = graycoprops(glcm, p)[0]
        features.extend(values)

    # BONUS: Entropy
    for angle_index in range(4):
        matrix = glcm[:, :, 0, angle_index]
        entropy = -np.sum(matrix * np.log2(matrix + 1e-10))
        features.append(entropy)

    # BONUS: Variance
    for angle_index in range(4):
        matrix = glcm[:, :, 0, angle_index]
        variance = np.var(matrix)
        features.append(variance)

    return features

# BONUS:Shape Features (Hu Moments)
def extract_hu_moments(gray):
    moments = cv2.moments(gray)
    hu = cv2.HuMoments(moments)
    hu = [v[0] for v in hu]  # 7 values
    return hu

# BONUS:Color Features (Hsv Average & Variance)
def extract_color_features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    features = [
        np.mean(H), np.mean(S), np.mean(V),
        np.var(H), np.var(S), np.var(V)
    ]
    return features

# 3) Feature Extraction From All Images

all_features = []

for idx, img_path in enumerate(image_paths):

    print(f"İşlenen resim: {idx+1}/{len(image_paths)} → {img_path}")

    # Read the image
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
      
    # Noise Reduction (Gaussian Blur)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # GLCM features
    glcm_features = extract_glcm_features(gray)

    # Hu Moments
    hu = extract_hu_moments(gray)

    # Color features
    color = extract_color_features(img)

    # Combine all features
    feature_vector = glcm_features + hu + color

    # Add the label at the end
    feature_vector.append(labels[idx])
    
    all_features.append(feature_vector)


# 4) Save In Arff Format

# Automatically generate feature names
glcm_feature_names = [
    f"{prop}_{angle}" 
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "asm"]
    for angle in ["0", "45", "90", "135"]
]

entropy_names = [f"entropy_{a}" for a in ["0","45","90","135"]]
variance_names = [f"variance_{a}" for a in ["0","45","90","135"]]
hu_names = [f"hu_{i+1}" for i in range(7)]
color_names = ["H_mean","S_mean","V_mean","H_var","S_var","V_var"]

attribute_names = glcm_feature_names + entropy_names + variance_names + hu_names + color_names + ["class"]

with open("texture_dataset.arff", "w") as f:
    # Relation
    f.write("@RELATION texture_dataset\n\n")

    # Attributes
    for name in attribute_names[:-1]:
        f.write(f"@ATTRIBUTE {name} NUMERIC\n")

    # Class attribute
    class_labels = ",".join(sorted(list(set(labels))))
    f.write(f"@ATTRIBUTE class {{{class_labels}}}\n\n")

    # Data
    f.write("@DATA\n")
    for row in all_features:
        f.write(",".join(map(str, row)) + "\n")

print("\nARFF file successfully created → texture_dataset.arff")

#Save Also As CSV (For WEKA Visualization)

# Convert to Pandas DataFrame
df = pd.DataFrame(all_features, columns=attribute_names)

# Save CSV
df.to_csv("texture_dataset.csv", index=False, encoding="utf-8")

print("\nCSV file successfully created → texture_dataset.csv")
