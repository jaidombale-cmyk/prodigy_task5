# Food Recognition and Calorie Estimation
# Dataset: Food-101
# Model: Pretrained ResNet (PyTorch)
# Author: GitHub Copilot

import os
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import json

# 1. Load Food-101 class names
CLASSES_PATH = os.path.join('food-101', 'food-101', 'meta', 'classes.txt')
with open(CLASSES_PATH, 'r') as f:
    FOOD_CLASSES = [line.strip() for line in f.readlines()]

# 2. Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def load_image(img_path):
    img = Image.open(img_path).convert('RGB')
    return transform(img).unsqueeze(0)

# 3. Food-to-calorie mapping (example values, extend as needed)
FOOD_CALORIES = {
    'apple_pie': 296,
    'baby_back_ribs': 320,
    'baklava': 335,
    'beef_carpaccio': 150,
    'beef_tartare': 180,
    'beet_salad': 90,
    'beignets': 250,
    'bibimbap': 560,
    'bread_pudding': 220,
    'breakfast_burrito': 305,
    'bruschetta': 170,
    # ... add more classes as needed ...
}

def get_calories(food_class):
    return FOOD_CALORIES.get(food_class, 'Unknown')

# 4. Load pretrained ResNet model for food classification
model = models.resnet18(pretrained=True)
model.fc = torch.nn.Linear(model.fc.in_features, len(FOOD_CLASSES))

# For demo, we won't train. In practice, load a fine-tuned checkpoint:
# model.load_state_dict(torch.load('food101_resnet18.pth'))
model.eval()

# 5. Inference: Predict food class and estimate calories
def predict_food_and_calories(img_path):
    img_tensor = load_image(img_path)
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        food_class = FOOD_CLASSES[predicted.item()]
        calories = get_calories(food_class)
    return food_class, calories

if __name__ == '__main__':
    # Example usage: predict on a sample image
    sample_img = os.path.join('food-101', 'food-101', 'images', 'apple_pie', '1005649.jpg')
    if os.path.exists(sample_img):
        food, cal = predict_food_and_calories(sample_img)
        print(f"Predicted food: {food}\nEstimated calories: {cal}")
    else:
        print("Sample image not found. Please provide a valid image path.")