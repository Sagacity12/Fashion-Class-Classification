import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random

fashion_train_df = pd.read_csv('fashion-MNIST-dataset/fashion-mnist_train.csv', sep= ',')

fashion_test_df = pd.read_csv('fashion-MNIST-dataset/fashion-mnist_test.csv', sep= ',')

print(fashion_train_df.head())
print(fashion_test_df.head())

training =  np.array(fashion_train_df, dtype= np.float32)
test = np.array(fashion_test_df, dtype= np.float32)

i = random.randint(1, 6000)
label = training[i, 0]
plt.imshow(training[i, 1:].reshape(28,28))
print(label)
plt.show()

W_grid = 15
L_grid = 15

fig, axes = plt.subplots(W_grid, L_grid, figsize= (17,17))
axes = axes.flatten()
n_training = len(training)

for i in np.arange(0, W_grid * L_grid):
    index = np.random.randint(0,n_training)
    axes[i].imshow(training[index, 1:].reshape(28,28))
    axes[i].set_title(training[index, 0], fontsize = 8)
    axes[i].axis('off')

plt.subplots_adjust(hspace=0.5)
plt.show()
