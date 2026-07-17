# Flower Recognition CNN Application

A premium, interactive web application built with **Streamlit** and **TensorFlow / Keras** to classify flower images. The model utilizes a pre-trained **EfficientNetB0** architecture as a feature extractor, fine-tuned on a 5-class flower dataset.

## Features
- **Upload Image**: Drag and drop flower images (JPG, JPEG, PNG).
- **CNN Classification**: Real-time predictions powered by an EfficientNetB0 CNN model.
- **Detailed Probability Breakdown**: Elegant interactive visualizations showing predictions for each class.
- **Model Details**: Interactive sidebar displaying the model specs, size, parameters, and architecture details.

## Project Structure
```text
e:\FlowerRecoCNN\
├── Model/
│   └── flower_recognition_efficientnet.keras  # Trained Keras model
├── app.py                                    # Streamlit app logic
├── requirements.txt                          # Dependencies
├── .gitignore                                # Git ignore file
└── README.md                                 # Project documentation
```

## Supported Flower Classes
1. **Daisy**
2. **Dandelion**
3. **Rose**
4. **Sunflower**
5. **Tulip**

## Local Setup

### 1. Install Dependencies
Ensure you have Python 3.9+ installed. Install the dependencies using pip:
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit App
Launch the web interface locally:
```bash
streamlit run app.py
```
Open your browser and navigate to the local address displayed (typically `http://localhost:8501`).

## Pushing to GitHub/Git
To push this project to your repository:
```bash
# Initialize git
git init

# Add and commit files
git add .
git commit -m "Initial commit: Streamlit app and trained model"

# Rename branch to main
git branch -M main

# Link to your remote repository and push
git remote add origin <your-repository-url>
git push -u origin main
```
