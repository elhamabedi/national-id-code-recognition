## National ID Code Recognition with Deep Learning

This project implements a specialized deep learning solution for recognizing Iranian national ID codes from synthetically generated document images. Instead of using a single end-to-end model, we train 10 separate digit-specific models (one for each position in the 10-digit code), which significantly improves recognition accuracy by accounting for positional characteristics and font variations in national ID documents.


## Dataset Generation
The synthetic dataset was generated using a custom Persian text rendering pipeline:


## How It Works
### Core Architecture: Position-Specific Digit Recognition
#### Why Position-Specific Models?
Iranian national ID codes exhibit position-dependent characteristics:


+ Positions 1-3: Geographic coding patterns (province/county identifiers)


+ Positions 4-9: Sequential numbering with statistical dependencies


+ Position 10: Checksum digit calculated from previous digits


+ Font variations: Subtle rendering differences per position due to printing constraints


Training separate models per position allows each classifier to learn position-specific features, significantly improving accuracy compared to a single monolithic model.

### Technical Workflow
#### Image Preprocessing
+ Convert to grayscale (reduce dimensionality)
+ Crop standardized national code region (275, 82, 405, 107)
+ Segment individual digits with 1px spacing between digits
+ Normalize pixel values to [0, 1] range
#### Model Training
+ Train 10 independent MLP classifiers (one per digit position)
+ Each model processes 300 features (12×25 flattened digit image)
+ Architecture: 300 → 128 → 64 → 32 → 16 → 10 with ReLU activations
+ Strategic dropout layers (0.3 → 0.3 → 0.2) for regularization
+ Adam optimizer with sparse categorical crossentropy loss
#### Overfitting Prevention
+ 70/15/15 train/validation/test split
+ Comprehensive gap analysis between training/validation/test accuracy
+ Early stopping based on validation performance
+ Position-specific evaluation to detect localized overfitting
#### Prediction Pipeline
+ Segment digits from input image using fixed geometry
+ Pass each digit through its position-specific classifier
+ Concatenate predictions to form final 10-digit code
+ No post-processing or checksum validation (pure recognition)

## Project Structure

```
National ID Code Recognition/
├── nationalID.ipynb       # Main training/evaluation pipeline
├── data/                    # Synthetic dataset (3,000+ images)
│   └── [10-digit-code].png  # Filename = ground truth label
├── models/                  # Trained digit-specific models (after training)
│   ├── digit_1.h5
│   ├── digit_2.h5
│   └── ...
├── README.md
```
