from keras import layers
from keras import Model
from keras import ops
import numpy as np
from Classificaltion_Evaluation import ClassificationEvaluation
from keras.src.optimizers import Adam


def Model_Deep_CFL(train_data, train_target, test_data, test_target, EP=None):
    if EP is None:
        EP = 20
    IMG_SIZE = 32

    Train_X = np.zeros((train_data.shape[0], IMG_SIZE, IMG_SIZE, 3), dtype='float32')
    for i in range(train_data.shape[0]):
        temp = np.resize(train_data[i], (IMG_SIZE * IMG_SIZE, 3))
        Train_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 3))

    Test_X = np.zeros((test_data.shape[0], IMG_SIZE, IMG_SIZE, 3), dtype='float32')
    for i in range(test_data.shape[0]):
        temp = np.resize(test_data[i], (IMG_SIZE * IMG_SIZE, 3))
        Test_X[i] = np.reshape(temp, (IMG_SIZE, IMG_SIZE, 3))

    train_target = np.asarray(train_target).astype('float32')
    test_target = np.asarray(test_target).astype('float32')

    if train_target.ndim > 1 and train_target.shape[-1] > 1:
        train_target = np.argmax(train_target, axis=1)

    if test_target.ndim > 1 and test_target.shape[-1] > 1:
        test_target = np.argmax(test_target, axis=1)

    train_target = train_target.reshape(-1, 1)
    test_target = test_target.reshape(-1, 1)

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # Deep-CFL Base Encoder
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    # Projection Head
    z = layers.Dense(128, activation='relu')(x)
    z = layers.Dense(64, activation=None)(z)
    z = layers.UnitNormalization(axis=-1)(z)

    # Classification Head
    x = layers.Dense(128, activation='relu')(z)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)

    def DeepCFL_Loss(y_true, y_pred):
        epsilon = 1e-7
        y_pred = ops.clip(y_pred, epsilon, 1 - epsilon)
        bce = -(y_true * ops.log(y_pred) + (1 - y_true) * ops.log(1 - y_pred))
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        focal = ops.power(1 - pt, 2) * bce
        return ops.mean(focal)

    model.compile(optimizer=Adam(learning_rate=0.001),  loss=DeepCFL_Loss, metrics=['accuracy'])
    model.summary()
    min_train = min(Train_X.shape[0], train_target.shape[0])
    Train_X = Train_X[:min_train]
    train_target = train_target[:min_train]
    min_test = min(Test_X.shape[0], test_target.shape[0])
    Test_X = Test_X[:min_test]
    test_target = test_target[:min_test]
    model.fit(Train_X, train_target, epochs=EP, batch_size=32, validation_data=(Test_X, test_target), verbose=1)
    pred = model.predict(Test_X)
    avg = np.mean(pred)
    pred[pred >= avg] = 1
    pred[pred < avg] = 0
    pred = pred.astype('int')
    test_target = np.asarray(test_target).astype('int')
    Eval = ClassificationEvaluation(test_target, pred)
    return Eval, pred

