
from pathlib import Path
import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "dataset"

image_size = (128, 128)
batch_size = 16
epochs = 15

train_ds = keras.utils.image_dataset_from_directory(
    data_dir / "train",
    image_size=image_size,
    batch_size=batch_size,
    label_mode="int"
)

class_names = train_ds.class_names

val_ds = keras.utils.image_dataset_from_directory(
    data_dir / "val",
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    label_mode="int"
)

test_ds = keras.utils.image_dataset_from_directory(
    data_dir / "test",
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    label_mode="int",
    shuffle=False
)

print("Найденные классы:", class_names)

autotune = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(autotune)
val_ds = val_ds.prefetch(autotune)
test_ds = test_ds.prefetch(autotune)

model = keras.Sequential([
    keras.Input(shape=(128, 128, 3)),
    layers.Rescaling(1.0 / 255),
    layers.Conv2D(16, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.GlobalAveragePooling2D(),
    layers.Dense(64, activation="relu"),
    layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs
)

test_loss, test_accuracy = model.evaluate(test_ds)

print("Точность на тестовых данных:", round(test_accuracy * 100, 2), "%")

model.save(base_dir / "model.keras")

with open(base_dir / "classes.json", "w", encoding="utf-8") as file:
    json.dump(class_names, file, ensure_ascii=False, indent=4)

print("Обучение завершено!")
print("Модель сохранена.")
