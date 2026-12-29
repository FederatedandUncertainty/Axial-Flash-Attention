import numpy as np
from tensorflow.keras.layers import Input, Lambda, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.applications.densenet import DenseNet121, preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img
from tensorflow.keras.models import Sequential
from Classificaltion_Evaluation import ClassificationEvaluation


def Model_DenseNet121(Train_Data, Train_target, Test_data, Test_Target):
    IMG_SIZE = [224, 224]
    Train_X = np.zeros((Train_Data.shape[0], IMG_SIZE[0], IMG_SIZE[1], 3))
    for i in range(Train_Data.shape[0]):
        temp = np.resize(Train_Data[i], (IMG_SIZE[0] * IMG_SIZE[1], 3))
        Train_X[i] = np.reshape(temp, (IMG_SIZE[0], IMG_SIZE[1], 3))

    Test_X = np.zeros((Test_data.shape[0], IMG_SIZE[0], IMG_SIZE[1], 3))
    for i in range(Test_data.shape[0]):
        temp = np.resize(Test_data[i], (IMG_SIZE[0] * IMG_SIZE[1], 3))
        Test_X[i] = np.reshape(temp, (IMG_SIZE[0], IMG_SIZE[1], 3))

    densenet = DenseNet121(input_shape=IMG_SIZE + [3], weights='imagenet', include_top=False)
    x = Flatten()(densenet.output)
    prediction = Dense(1, activation='sigmoid')(x)
    model = Model(inputs=densenet.input, outputs=prediction)
    model.summary()
    model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(Train_X, Train_target, epochs=1, batch_size=64)
    pred = model.predict(Test_X)
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0
    pred = pred.astype('int')
    Eval = ClassificationEvaluation(Test_Target, pred)
    return Eval, pred
