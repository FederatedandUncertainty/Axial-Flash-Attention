import numpy as np
from keras import layers
from keras import Model
from keras import ops
from keras.src.optimizers import Adam
from Classificaltion_Evaluation import ClassificationEvaluation


def Model_XG_FedAIT(train_data, train_target, test_data, test_target, EP=None):
    if EP is None:
        EP = 20

    train_data = np.asarray(train_data, dtype='float32')
    test_data = np.asarray(test_data, dtype='float32')

    Train_X = train_data.reshape(train_data.shape[0], -1)
    Test_X = test_data.reshape(test_data.shape[0], -1)

    train_target = np.asarray(train_target).astype('float32')
    test_target = np.asarray(test_target).astype('float32')

    if train_target.ndim > 1 and train_target.shape[-1] > 1:
        train_target = np.argmax(train_target, axis=1)

    if test_target.ndim > 1 and test_target.shape[-1] > 1:
        test_target = np.argmax(test_target, axis=1)

    train_target = train_target.reshape(-1, 1)
    test_target = test_target.reshape(-1, 1)

    inputs = layers.Input(shape=(Train_X.shape[1],))

    # Feature Transformation Layer
    x = layers.Dense(256, activation='relu')(inputs)
    x = layers.BatchNormalization()(x)

    # XGBoost-Inspired Feature Interaction Layer
    branch1 = layers.Dense(128, activation='relu')(x)
    branch2 = layers.Dense(128, activation='sigmoid')(x)
    branch3 = layers.Dense(128, activation='tanh')(x)

    x = layers.Multiply()([branch1, branch2])
    x = layers.Add()([x, branch3])
    x = layers.LayerNormalization()(x)

    # Federated Feature Aggregation Layer
    local1 = layers.Dense(128, activation='relu')(x)
    local2 = layers.Dense(128, activation='relu')(x)
    local3 = layers.Dense(128, activation='relu')(x)

    aggregated = layers.Average()([local1, local2, local3])
    aggregated = layers.Dense(64, activation='relu')(aggregated)
    aggregated = layers.Dropout(0.3)(aggregated)

    # Adaptive Feature Integration Layer
    attention = layers.Dense(64, activation='sigmoid')(aggregated)
    x = layers.Multiply()([aggregated, attention])
    x = layers.Dense(32, activation='relu')(x)

    # Binary Classification Layer
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs)

    def XG_FedAIT_Loss(y_true, y_pred):
        epsilon = 1e-7
        y_pred = ops.clip(y_pred, epsilon, 1 - epsilon)
        bce = -(y_true * ops.log(y_pred) +
                (1 - y_true) * ops.log(1 - y_pred))
        pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
        focal = ops.power(1 - pt, 2) * bce
        return ops.mean(focal)

    model.compile(optimizer=Adam(learning_rate=0.001), loss=XG_FedAIT_Loss, metrics=['accuracy'])
    model.summary()
    min_train = min(Train_X.shape[0], train_target.shape[0])
    Train_X = Train_X[:min_train]
    train_target = train_target[:min_train]
    min_test = min(Test_X.shape[0], test_target.shape[0])
    Test_X = Test_X[:min_test]
    test_target = test_target[:min_test]
    model.fit(Train_X, train_target,  epochs=EP,  batch_size=32, validation_data=(Test_X, test_target), verbose=1)
    pred = model.predict(Test_X)
    avg = np.mean(pred)
    pred[pred >= avg] = 1
    pred[pred < avg] = 0
    pred = pred.astype('int')
    test_target = np.asarray(test_target).astype('int')
    Eval = ClassificationEvaluation(test_target, pred)
    return Eval, pred
