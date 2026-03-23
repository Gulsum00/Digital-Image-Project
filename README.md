# Digital Image Processing Project

A Python-based image processing project that extracts texture, shape, and color features from images and converts them into machine learning–ready datasets.

---

## Overview

This project processes a labeled image dataset and extracts meaningful features using image processing techniques. The extracted features are then exported into `.ARFF` and `.CSV` formats for further analysis or machine learning applications.

The system automatically scans dataset folders, processes images, and generates structured data for tools like **WEKA**.

---

##  Features

- Automatic dataset scanning (folder-based class labeling)
- Image preprocessing (grayscale + noise reduction)
- Feature extraction:
  - **GLCM (Gray-Level Co-occurrence Matrix)**
  - **Entropy & Variance (bonus features)**
  - **Hu Moments (shape features)**
  - **HSV Color statistics (mean & variance)**
- Multi-angle texture analysis (0°, 45°, 90°, 135°)
- Output generation:
  - `.ARFF` file (for WEKA)
  - `.CSV` file (for general use)

---

##  Extracted Features

### Texture Features (GLCM)
- Contrast  
- Dissimilarity  
- Homogeneity  
- Energy  
- Correlation  
- ASM  

Each feature is calculated in **4 directions**, resulting in a rich texture representation.

###  Additional Features
- Entropy (4 directions)  
- Variance (4 directions)  

### Shape Features
- Hu Moments (7 invariant features)

###  Color Features (HSV)
- Mean of H, S, V  
- Variance of H, S, V  

---

##  Dataset Structure

The dataset should be organized as follows:

```
My Dataset/
├── Class1/
│   ├── image1.jpg
│   ├── image2.png
├── Class2/
│   ├── image3.jpg
│   ├── image4.png
```

Each folder name is automatically used as the **class label**.

---

##  Getting Started

### 1. Requirements

- Python 3.x  
- Required libraries:

```bash
pip install opencv-python numpy pandas scikit-image
```

### 2. Run the Project

```bash
python Kod.py
```

The script will:

- Read all images from the dataset  
- Extract features  
- Generate output files  

---

## Output Files

- `texture_dataset.arff` → For WEKA  
- `texture_dataset.csv` → For general analysis  

---

##  Example Workflow

1. Place images into class-based folders  
2. Run the script  
3. Load `.ARFF` file into WEKA  
4. Train a machine learning model  

---

##  Learning Outcomes

This project demonstrates:

- Image preprocessing techniques  
- Feature extraction methods  
- Texture analysis using GLCM  
- Shape analysis with Hu Moments  
- Color analysis in HSV space  
- Dataset preparation for machine learning  

---

##  Notes

- Supports `.jpg`, `.jpeg`, `.png` formats :contentReference[oaicite:0]{index=0}  
- Applies Gaussian blur for noise reduction  
- Automatically detects classes from folder names  

---

##  File

```
Kod.py
```

---

##  Purpose

This project was developed for a **Digital Image Processing course** to apply theoretical concepts in a practical and structured way.
