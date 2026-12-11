# Шаг 1. Посмотрите на пиксели
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

digits = load_digits()
img = digits.images[8]
print('Форма:', img.shape, 'метка:', digits.target[8])
print(img)
print('Число признаков:', img.ravel().size)

# Шаг 2. Примените фильтр
blur = img.copy()
for row in range(1,7):
    for col in range(1,7):
        patch = img[row-1:row+2, col-1:col+2]
        blur[row,col] = patch.mean()
fig, axes = plt.subplots(1,2)
for ax, a, title in zip(axes, [img,blur], ['Original','Blur']):
    ax.imshow(a, cmap='gray', vmin=0, vmax=16)
    ax.set_title(title)
    ax.axis('off')
fig.savefig('pixels_8.png', dpi=150)
plt.close(fig)


# Шаг 3. Обучите и проверьте распознаватель
X_train, X_test, y_train, y_test = train_test_split(
    digits.data/16, digits.target, test_size=0.25,
    stratify=digits.target, random_state=42)
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300,
                      random_state=42, early_stopping=True)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print('Accuracy:', round(accuracy_score(y_test,pred),3))
print('Матрица:\n', confusion_matrix(y_test,pred))
joblib.dump(model, 'digits_model.joblib')
restored = joblib.load('digits_model.joblib')
print('Первая цифра:', restored.predict(X_test[:1])[0])
wrong = np.flatnonzero(pred != y_test)
if len(wrong):
    i = wrong[0]
    plt.imshow(X_test[i].reshape(8,8), cmap='gray')
    plt.title(f'True {y_test[i]}, predicted {pred[i]}')
    plt.axis('off')
    plt.savefig('mistake.png', dpi=150)
    plt.close()

#Задание 2.
true_label = digits.target[0]   # или target[8], если делаете на новой цифре
p_orig = model.predict((img/16).reshape(1, -1))[0]
p_blur = model.predict((blur/16).reshape(1, -1))[0]
print('Настоящая метка:', true_label)
print('Прогноз по исходной:', p_orig)
print('Прогноз по сглаженной:', p_blur)

#Задание 3.
pred = model.predict(X_test)
wrong = np.where(pred != y_test)[0]

fig, axes = plt.subplots(2, 2, figsize=(5, 5))
for k, idx in enumerate(wrong[:4]):
    ax = axes.ravel()[k]
    ax.imshow(X_test[idx].reshape(8, 8), cmap='gray', vmin=0, vmax=1)
    ax.set_title(f'Настоящая: {y_test[idx]}\nПредсказана: {pred[idx]}')
    ax.axis('off')
while k < 3:                      # если ошибок меньше 4 — гасим лишние панели
    axes.ravel()[k].axis('off')
    k += 1
plt.tight_layout()
plt.savefig('errors.png', dpi=120)
plt.close()

#Многократное сглаживание одной картикнки.
cur = digits.images[0].copy()
for n in range(1, 11):
    tmp = cur.copy()
    for i in range(1, 7):
        for j in range(1, 7):
            tmp[i, j] = cur[i-1:i+2, j-1:j+2].mean()
    cur = tmp
    p = model.predict((cur/16).reshape(1, -1))[0]
    print(f'Сглаживание #{n}: прогноз = {p}',
          'ОШИБКА!' if p != digits.target[0] else '(верно)')
