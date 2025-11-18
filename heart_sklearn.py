import joblib
from preprocess import load_data
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
import os

if  __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler = load_data()
    
    #flatten the rnn shape back
    X_train_flat=X_train.reshape(X_train.shape[0],X_train.shape[2])
    X_test_flat=X_test.reshape(X_test.shape[0],X_test.shape[2])
    
    
    model=LogisticRegression(max_iter=1000)
    model.fit(X_train_flat,y_train)
    preds=model.predict(X_test_flat)
    
    
    acc=accuracy_score(y_test,preds)
    print(f'logistic Regression Accuracy:{acc*100:2f}%')
    

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, 'models/sklearn_model.pkl')

    
    


    