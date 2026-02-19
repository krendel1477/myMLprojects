from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
import numpy as np
import matplotlib.pyplot as plt


def load_data(path='mnist.npz'): 
    with np.load(path, allow_pickle=True) as f:
        x_train, y_train = f['x_train'], f['y_train']
        x_test, y_test = f['x_test'], f['y_test']

    return (x_train, y_train), (x_test, y_test)

(x_train, y_train), (x_test, y_test) = load_data(path="mnist.npz")
print(x_train.shape, y_train.shape)


def image2num_pixels(image):
    return np.count_nonzero(image > 0)

class LRegressionClassifier:
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000, solver="lbfgs", multi_class="multinomial", n_jobs=-1)
        self.scaler = StandardScaler()

    def fit(self, x_train, y_train):
        x_train_flat = x_train.reshape(x_train.shape[0], -1)
        x_train_scaled = self.scaler.fit_transform(x_train_flat)
        
        self.model.fit(x_train_scaled, y_train)

    def predict(self, x_test):
        x_test_flat = x_test.reshape(x_test.shape[0], -1)
        x_test_scaled = self.scaler.transform(x_test_flat)
        return self.model.predict(x_test_scaled)

class GradientClassifier(object):
    def __init__(self):
        self.model = GradientBoostingClassifier(n_estimators=50, learning_rate=0.1, max_depth=2)
        self.scaler = StandardScaler()

    def fit(self, x_train, y_train):
        x_train_flat = x_train.reshape(x_train.shape[0], -1)
        x_train_scaled = self.scaler.fit_transform(x_train_flat)
        
        self.model.fit(x_train_scaled, y_train)

    def predict(self, x_test):
        x_test_flat = x_test.reshape(x_test.shape[0], -1)
        x_test_scaled = self.scaler.transform(x_test_flat)
        return self.model.predict(x_test_scaled)

class SVMClassifier:
    def __init__(self):
        self.model = SVC(kernel="rbf", C=1.0)
        self.scaler = StandardScaler()  

    def fit(self, x_train, y_train):
        x_train_flat = x_train.reshape(x_train.shape[0], -1)
        x_train_scaled = self.scaler.fit_transform(x_train_flat)
        self.model.fit(x_train_scaled, y_train)

    def predict(self, x_test):
        x_test_flat = x_test.reshape(x_test.shape[0], -1)
        x_test_scaled = self.scaler.transform(x_test_flat)
        return self.model.predict(x_test_scaled)
    
class RForestClassifier:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1)
        self.scaler = StandardScaler()  

    def fit(self, x_train, y_train):
        x_train_flat = x_train.reshape(x_train.shape[0], -1)
        x_train_scaled = self.scaler.fit_transform(x_train_flat)
        self.model.fit(x_train_scaled, y_train)

    def predict(self, x_test):
        x_test_flat = x_test.reshape(x_test.shape[0], -1)
        x_test_scaled = self.scaler.transform(x_test_flat)
        return self.model.predict(x_test_scaled)
    
class SosediClassifier:
    def __init__(self):
        self.model = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
        self.scaler = StandardScaler()  

    def fit(self, x_train, y_train):
        x_train_flat = x_train.reshape(x_train.shape[0], -1)
        x_train_scaled = self.scaler.fit_transform(x_train_flat)
        self.model.fit(x_train_scaled, y_train)

    def predict(self, x_test):
        x_test_flat = x_test.reshape(x_test.shape[0], -1)
        x_test_scaled = self.scaler.transform(x_test_flat)
        return self.model.predict(x_test_scaled)

def accuracy_score(pred, gt):
    return np.mean(pred==gt)

cls1 = LRegressionClassifier()
cls2 = GradientClassifier()
cls3 = SVMClassifier()
cls4 = RForestClassifier()
cls5 = SosediClassifier()

cls1.fit(x_train, y_train)
cls2.fit(x_train, y_train)
cls3.fit(x_train, y_train)
cls4.fit(x_train, y_train)
cls5.fit(x_train, y_train)

pred1 = cls1.predict(x_test)
pred2 = cls2.predict(x_test)
pred3 = cls3.predict(x_test)
pred4 = cls4.predict(x_test)
pred5 = cls5.predict(x_test)

print('LRegressionClassifier accuracy is %.4f' % accuracy_score(pred1, y_test)) # по итогам работы выдало 0.9215 точности (за 14 секунд)    
print('GradientClassifier accuracy is %.4f' % accuracy_score(pred2, y_test)) # по итогам работы выдало 0.8923 точности (за 8.30 минут)
print('SVMClassifier accuracy is %.4f' % accuracy_score(pred3, y_test)) # по итогам работы выдало 0.9660 точности (за 5 минут)
print('RForestClassifier accuracy is %.4f' % accuracy_score(pred4, y_test)) # по итогам работы выдало 0.9477 точности (за 2.9 секунд)
print('SosediClassifier accuracy is %.4f' % accuracy_score(pred5, y_test)) # по итогам работы выдало 0.9443 точности (за 4.3 секунд)
# не знаю почему но может не компилиться в py но в ipynb все норм работает
# как буд-то бы лес выдал оптимальный результат
