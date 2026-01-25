import argparse
import os
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, applications
import tensorflow.keras.backend as K
import random

# Configure GPU memory growth (avoids uninitialized tensor error)
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("Crescimento de memória da GPU habilitado.")
    except RuntimeError as e:
        print(f"Erro na configuração da GPU: {e}")

def parse_args():
    
    parser = argparse.ArgumentParser(description='Script to train a Siamese Network on image dataset.')

    # Arguments
    parser.add_argument('-t', '--training_dir', help='path to training data', type=str, default='data')
    parser.add_argument('-v', '--validation_dir', help='path to validation data', type=str, default='data')
    parser.add_argument('-s', '--img_size', help='image size for training', type=int, default=224)
    parser.add_argument('-c', '--num_classes', help='number of classes in the dataset', type=int, default=7)
    parser.add_argument('-b', '--batch_size', help='batch size for training', type=int, default=16)
    parser.add_argument('-e', '--epochs', help='number of epochs to train', type=int, default=50)

    args = parser.parse_args()
    
    return args

# Data loading
def load_data(base_path, num_classes, img_size):
    images, labels = [], []
    if not os.path.exists(base_path):
        print(f"ERRO: {base_path} não encontrado.")
        return np.array([]), np.array([])
        
    for label in range(num_classes):
        dir_path = os.path.join(base_path, str(label))
        if os.path.exists(dir_path):
            files = [f for f in os.listdir(dir_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            print(f"Classe {label}: {len(files)} imagens.")
            for img_name in files:
                img = tf.keras.utils.load_img(os.path.join(dir_path, img_name), target_size=img_size[:2])
                img = tf.keras.utils.img_to_array(img) / 255.0
                images.append(img)
                labels.append(label)
    return np.array(images).astype('float32'), np.array(labels).astype('int32')

# Given images and labels, create positive and negative pairs
def create_pairs(x, y, num_classes, multiplier=8):

    pair_images, pair_labels = [], []
    digit_indices = [np.where(y == i)[0] for i in range(num_classes)]
    
    for _ in range(multiplier):
        for idx1 in range(len(x)):
            x1, label = x[idx1], y[idx1]
            # Positive Pair
            if len(digit_indices[label]) > 1:
                idx2 = random.choice(digit_indices[label])
                pair_images.append([x1, x[idx2]])
                pair_labels.append(1.0)
            # Negative Pair
            other_label = random.choice([i for i in range(num_classes) if i != label])
            if len(digit_indices[other_label]) > 0:
                idx3 = random.choice(digit_indices[other_label])
                pair_images.append([x1, x[idx3]])
                pair_labels.append(0.0)
    return np.array(pair_images), np.array(pair_labels)


# TF.DATA PIPELINE (MEMORY STABILITY)
def prepare_dataset(pairs_x, pairs_y, batch_size, shuffle=True):
    # pairs_x shape: (N, 2, 224, 224, 3)
    ds = tf.data.Dataset.from_tensor_slices(
        ((pairs_x[:, 0], pairs_x[:, 1]), pairs_y)
    )
    if shuffle:
        ds = ds.shuffle(buffer_size=1024)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

# Contrastive Loss Function
def contrastive_loss(y_true, y_pred):
    margin = 1.5
    y_true = tf.cast(y_true, tf.float32)
    return tf.reduce_mean(y_true * tf.square(y_pred) + 
                          (1 - y_true) * tf.square(tf.maximum(margin - y_pred, 0)))

# Model Definition
def build_model(img_size):
    base = applications.MobileNetV2(input_shape=img_size, include_top=False, weights='imagenet')
    base.trainable = True
    for layer in base.layers[:-20]: layer.trainable = False

    inputs = layers.Input(img_size)
    # Augmentation for repeatable patterns
    x = layers.RandomRotation(0.5)(inputs)
    x = layers.RandomZoom(0.2)(x)
    x = base(x)
    
    # Combined Pooling for texture details
    avg_p = layers.GlobalAveragePooling2D()(x)
    max_p = layers.GlobalMaxPooling2D()(x)
    combined = layers.Concatenate()([avg_p, max_p])
    
    x = layers.Dense(512, activation='relu')(combined)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Lambda(lambda t: K.l2_normalize(t, axis=1))(x)
    
    embedding_net = Model(inputs, x, name="Embedder")

    input_a, input_b = layers.Input(img_size), layers.Input(img_size)
    feat_a, feat_b = embedding_net(input_a), embedding_net(input_b)
    
    dist = layers.Lambda(lambda v: K.sqrt(K.maximum(K.sum(K.square(v[0]-v[1]), axis=1, keepdims=True), K.epsilon())))([feat_a, feat_b])
    
    return Model(inputs=[input_a, input_b], outputs=dist)

# def train(train_path, train_dir):
if __name__ == "__main__":

    args = parse_args()

    train_path = args.training_dir
    val_path = args.validation_dir
    num_classes = args.num_classes
    batch_size = args.batch_size
    epochs = args.epochs
    img_size = (args.img_size, args.img_size, 3)
   
    x_train, y_train = load_data(train_path, num_classes, img_size)
    x_val, y_val = load_data(val_path, num_classes, img_size)

    result_path = os.path.join(f'results')
    os.makedirs(result_path, exist_ok=True)

    if len(x_train) > 0 and len(x_val) > 0:

        # Create  training and validation pairs
        train_pairs_x, train_pairs_y = create_pairs(x_train, y_train, num_classes, multiplier=10)
        val_pairs_x, val_pairs_y = create_pairs(x_val, y_val, num_classes, multiplier=4)

        # Create TF.data datasets
        train_ds = prepare_dataset(train_pairs_x, train_pairs_y, batch_size)
        val_ds = prepare_dataset(val_pairs_x, val_pairs_y, batch_size, shuffle=False)

        model = build_model(img_size=img_size)
        model.compile(loss=contrastive_loss, optimizer=tf.keras.optimizers.Adam(1e-4))

        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(result_path, "model_val.h5"),
                monitor="val_loss",
                save_best_only=True,
                verbose=1
            ),
            tf.keras.callbacks.TensorBoard(
                log_dir=os.path.join(result_path, "logs")
            )
        ]

        print("Starting training...")
        start_time = time.time()
        model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
        t = time.time() - start_time

        # Save model
        model.save(os.path.join(result_path, "model.h5"))

        # One-shot inference
        print("\nOne-Shot Evaluation...")
        support_images = np.array([x_train[np.where(y_train == i)[0][0]] if len(np.where(y_train == i)[0]) > 0 else np.zeros(img_size) for i in range(num_classes)])
        
        correct = 0
        for i in range(len(x_val)):
            test_img_batch = np.repeat(np.expand_dims(x_val[i], 0), num_classes, axis=0)
            dists = model.predict([test_img_batch, support_images], verbose=0)
            if np.argmin(dists) == y_val[i]:
                correct += 1
        
        accuracy = correct/len(x_val)
        print(f"\Accuracy (training): {accuracy:.2%}")

        # Load best model for saving
        best_model = tf.keras.models.load_model(os.path.join(result_path, "model_val.h5"), custom_objects={'contrastive_loss': contrastive_loss})
        
        correct = 0
        for i in range(len(x_val)):
            test_img_batch = np.repeat(np.expand_dims(x_val[i], 0), num_classes, axis=0)
            dists = best_model.predict([test_img_batch, support_images], verbose=0)
            if np.argmin(dists) == y_val[i]:
                correct += 1
        
        val_accuracy = correct/len(x_val)
        print(f"\Accuracy (validation): {val_accuracy:.2%}")

        dict = {}
    
        dict['accuracy'] = accuracy
        dict['val_accuracy'] = val_accuracy
        dict['time'] = t

        with open(f"{result_path}/results.json", "w") as outfile: 
            json.dump(dict, outfile, indent=4)

    else:
        print("Check the image directories.")