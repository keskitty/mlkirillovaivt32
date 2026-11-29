import numpy as np
from PIL import Image
from tensorflow import keras

classes = ["Футболка", "Брюки", "Свитер", "Платье", "Пальто",
           "Сандалия", "Рубашка", "Кроссовок", "Сумка", "Ботинок"]

model = keras.models.load_model("model.keras")

(_, _), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
x_test = x_test.astype("float32") / 255
x_test = x_test.reshape(-1, 28, 28, 1)
y_test_cat = keras.utils.to_categorical(y_test, 10)

score = model.evaluate(x_test, y_test_cat, verbose=0)
print("Точность на тестовой выборке:", score[1])

while True:
    path = input("Введите путь к картинке (или exit для выхода): ")
    if path == "exit":
        break
    try:
        img = Image.open(path).convert("L").resize((28, 28))
    except Exception as e:
        print("Не удалось открыть файл:", e)
        continue

    x = np.array(img).astype("float32") / 255

    if x.mean() > 0.5:
        x = 1 - x

    x = x.reshape(1, 28, 28, 1)

    pred = model.predict(x, verbose=0)
    print("Это:", classes[np.argmax(pred)])