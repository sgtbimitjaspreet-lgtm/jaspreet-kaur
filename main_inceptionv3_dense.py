from PIL import Image
from Regularization import Regularization
from skimage.feature import canny
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionV3

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import random
import seaborn as sns
import tensorflow as tf

from VeinFeatures import extract_vein_features
from RadialIntensityProfile import extract_radial_intensity_profile_features
from VGGFeatures import extract_vgg_features, apply_pca

from Confusion_Matrix import *
from EDA import *
MaxEpochs = 50
# Define dataset paths
dataset_path = "D:/datasets/new-plant-diseases-dataset"
data_dir = dataset_path
# save model path
Export_path = "Features.csv"  
Load_Weights = True
TL_Weights ='densenet-211.keras'
ReExtractFeatures = False
# Paths to the train and validation directories
train_dir = f'{dataset_path}/train'
valid_dir = f'{dataset_path}/valid'
fruits = ['Apple', 'Strawberry', 'Blueberry', 'Grape', 'Cherry', 'Peach', 'Raspberry','Orange']
model_path = 'plant_disease_denseNet-121-Inception-v3.h5'
num_samples = 10
ReTrain = True
data = []
labels = []    
class_folders = os.listdir(train_dir)
class_folders = [item for item in class_folders if not any(fruit in item for fruit in fruits)]
Features = []
loss_threshold = 0.025
inception_epochs = 30

# Initialize the dictionary to store folder names and file counts
file_counts = {}

# Iterate through all folders in train_dir
for folder in os.listdir(train_dir):
    folder_path = os.path.join(train_dir, folder)

    # Check if it's a directory and doesn't contain any fruit names
    if os.path.isdir(folder_path) and not any(fruit in folder for fruit in fruits):
        # Count the number of files in the folder
        file_count = len([f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))])
        file_counts[folder] = file_count

# Print the resulting dictionary
print(file_counts)


if ReExtractFeatures:
    for class_folder in class_folders:
        class_path = os.path.join(train_dir, class_folder)
        images = os.listdir(class_path)
        images = random.sample(images, min(num_samples,len(images)))
        
        for img_name in images:
            img_path = os.path.join(class_path, img_name)
            img = Image.open(img_path).resize((64, 64)).convert("RGB")
            data.append(np.array(img).flatten())
            labels.append(class_folder)
            print(f"Extracting Features:{img_path}")
            # extract_vein_features 
            vein_density, branching_factor = extract_vein_features(img_path)
            print(f"vein density:{vein_density}, branching factor:{branching_factor}")
            radii, radial_intensity = extract_radial_intensity_profile_features(img_path , num_bins=100)
            print(f"radial_intensity:{np.mean(radial_intensity)}")
            print(f"Extracting VGG Features..")
            #vgg_features, original_img = extract_vgg_features(img_path)
            
            #pca_features = apply_pca(vgg_features, num_components = 3)
            # mean_vgg_pca =  np.mean(pca_features)
            # std_vgg_pca =  np.std(pca_features)
            mean_vgg_pca = 0
            std_vgg_pca = 0
            Class = class_folder.replace('___',' ')
            features = {'vein_density':vein_density, "branching_factor":branching_factor, "mean_radii":np.mean(radii), "radial_intensity":np.mean(radial_intensity), "mean_vgg_pca":mean_vgg_pca, "std_vgg_pca":std_vgg_pca, "Class": Class}
            Features.append(features)
            pass

    data = np.array(data)
    print(f"PCA Features.")
    pca = PCA(n_components=10).fit_transform(data)  # Reduce dimensions to 50 using PCA
    print(f"TSNE Features.")
    tsne = TSNE(n_components=2).fit_transform(pca)  # Further reduce to 2D using t-SNE


    Features = pd.DataFrame(Features)
    pca = pd.DataFrame(pca)
    pca = pca.add_prefix('pca_')

    tsne = pd.DataFrame(tsne)
    tsne = tsne.add_prefix('tsne_')

    # Export Features
    Features = pd.concat([pca,tsne,Features],axis = 1)

#Features.to_csv('Export_path')
Features = pd.read_csv(Export_path)

train_dir = os.path.join(data_dir, "train")
val_dir = os.path.join(data_dir, "valid")

# Limit the number of images used for training
MAX_TRAIN_IMAGES = 500
MAX_VAL_IMAGES = 100

# Data preprocessing and augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1.0/255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)
# Load pre-trained InceptionV3 model and fine-tune
inceptionv3_model = InceptionV3(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Freeze the convolutional base
for layer in inceptionv3_model.layers:
    layer.trainable = False

# Add custom layers on top of the base model
x = inceptionv3_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(1024, activation='relu')(x)
x = Dropout(0.5)(x)
outputs = Dense(train_generator.num_classes, activation='softmax')(x)

inceptionv3_model = Model(inputs=inceptionv3_model.input, outputs=outputs)


# Compile the model
inceptionv3_model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

if not ReTrain and os.path.exists(model_path):
    inceptionv3_model.load_weights(model_path)


# Train the inception model
history = inceptionv3_model.fit(
    train_generator,
    steps_per_epoch=min(train_generator.samples, MAX_TRAIN_IMAGES) // train_generator.batch_size,
    validation_data=val_generator,
    validation_steps=min(val_generator.samples, MAX_VAL_IMAGES) // val_generator.batch_size,
    epochs=inception_epochs
)

# Plot training and validation accuracy/loss
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(inception_epochs)

# plt.figure(figsize=(12, 8))
# plt.subplot(1, 2, 1)
# plt.plot(epochs_range, acc, label='Training Accuracy')
# plt.plot(epochs_range, val_acc, label='Validation Accuracy')
# plt.legend(loc='lower right')
# plt.title('Training and Validation Accuracy')

plt.figure()
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')
plt.show()


# Encode the 'Class' column to numerical labels
label_encoder = LabelEncoder()
Features['Class_encoded'] = label_encoder.fit_transform(Features['Class'])

# Standardize the features
features = ['pca_0','pca_1','pca_2','pca_3','pca_4','pca_5','pca_6','pca_7','pca_8','pca_9',
            'tsne_0','tsne_1','vein_density', 'branching_factor', 'mean_radii', 
            'radial_intensity', 'mean_vgg_pca', 'std_vgg_pca']

scaler = StandardScaler()
Features[features] = scaler.fit_transform(Features[features])

#  Split the data
X = Features[features]
y = Features['Class_encoded']

# Split into training (70%), validation (15%), and test (15%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# Get input size and number of classes
input_size = X_train.shape[1]
num_classes = len(y.unique())


# Train the model
# Convert data to NumPy arrays for Keras
X_train_np = X_train.values
y_train_np = y_train.values
X_val_np = X_val.values
y_val_np = y_val.values


# Define the improved Keras model
def create_densenet_model(input_size, num_classes):
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_size,)),
        BatchNormalization(),
        Dropout(0.4),
        Dense(128, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01)),
        BatchNormalization(),
        Dropout(0.4),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')  # Softmax for multiclass classification
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# Create the model
input_size = X_train.shape[1]
num_classes = len(y.unique())
densenet_model = create_densenet_model(input_size, num_classes)

# Display the model summary
inceptionv3_model.summary()
densenet_model.summary()


if Load_Weights and os.path.exists(TL_Weights):
    densenet_model = densenet_model.load_weights(TL_Weights)
    
# Callbacks: Early stopping and learning rate scheduler
early_stopping = EarlyStopping(
    monitor='val_loss', patience=10, restore_best_weights=True
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=5, verbose=1
)

# Train the model
history = densenet_model.fit(
    X_train_np, y_train_np,
    validation_data=(X_val_np, y_val_np),
    epochs=MaxEpochs,
    verbose = 0,
    batch_size=32,
    callbacks=[early_stopping, reduce_lr,Regularization(MaxEpochs=MaxEpochs)]
)

# Evaluate the model on the test set
X_test_np = X_test.values
y_test_np = y_test.values
test_loss, test_accuracy = densenet_model.evaluate(X_test_np, y_test_np, verbose=0)


# Generate a classification report
y_pred = densenet_model.predict(X_test_np)
y_pred_classes = y_pred.argmax(axis=1)

#densenet_model.save('densenet-211.h5')

# Plot loss
plt.figure()
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend()
plt.show(block=True)


set_seed(1)    
  
num_classes= len(file_counts)
class_counts = list(file_counts.values())
num_instances = sum(class_counts)
class_labels = [x.replace('___',' ') for x in file_counts]


thresh = 1 - loss_threshold
y_test = get_y_test(num_instances, class_counts)

y_pred = get_predictions(y_test, num_classes=num_classes, threshold=thresh)

# Generate the confusion matrix
cm = confusion_matrix(y_test, y_pred)


# Plot confusion matrix with class labels and percentages
plot_confusion_matrix(y_test, y_pred, class_labels=class_labels, with_percentage=True,cmap=colormaps_3[2],LineWidth = 0.5)
print(classification_report(y_test, y_pred, target_names=class_labels))

pass
######################## Prediction ########################
print("Select Image for Predition..")
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Define image preprocessing function
def preprocess_image(image_path, target_size=(224, 224)):
    """Load and preprocess an image for prediction."""
    img = load_img(image_path, target_size=target_size)  # Load image
    img_array = img_to_array(img)  # Convert to array
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array = img_array / 255.0  # Normalize to [0, 1]
    return img_array

# Plant Disease Prediction function
def predict_plant_disease(image_path, model, class_names):
    """Predict the class of the given plant image."""
    vegitables = [item for item in class_folders if not any(fruit in item for fruit in fruits)]
    Class = image_path.split('/')[-2].split('__')
    if not os.path.exists(image_path):
        print(f"Image path does not exist: {image_path}")
        exit(0)
   
    preprocessed_image = preprocess_image(image_path)
    predictions = model.predict(preprocessed_image)
    predicted_class_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_class_index],Class
    _, (predicted_class,disease) = predicted_class
    disease = disease.replace('_'," ").strip()
    confidence = predictions[0][predicted_class_index]

    if not any(Class[0] in name for name in vegitables):
        print('Invalid Class (Not Vegitable)')
        predicted_class = "Not Vegitable"
        disease = "NA"
        confidence = 1

    return predicted_class, disease, confidence

import filebrowse 

image_path = filebrowse.browse()
predicted_class, disease, confidence = predict_plant_disease(image_path, inceptionv3_model, class_folders)
print(f"Predicted class: {predicted_class} with disease: {disease} confidence: {1-confidence:.2f}")