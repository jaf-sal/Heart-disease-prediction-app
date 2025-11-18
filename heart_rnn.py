import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout
from preprocess import load_data
import os
from keras.models import load_model

def build_rnn(input_shape):
    model=Sequential([
        SimpleRNN(64,activation='relu',input_shape=input_shape),
        Dropout(0.3),
        Dense(32,activation='relu'),
        Dense(1,activation='sigmoid')
    ])
    model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])
    return model

if __name__ == "__main__":
    X_train,X_test,y_train,y_test,_=load_data()
    model=build_rnn((1,X_train.shape[2]))
    
    history=model.fit(X_train,y_train,epochs=30,batch_size=16,validation_data=(X_test,y_test))

    os.makedirs("models", exist_ok=True)
    model.save('models/rnn_model.h5')



    rnn_model = load_model("models/rnn_model.h5")

    
    loss,acc=model.evaluate(X_test,y_test)
    print(f'RNN Test accuracy:{acc*100:2f}%')