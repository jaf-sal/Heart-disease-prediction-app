import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path="heart.csv"):
    df=pd.read_csv(path)
    X=df.drop('target',axis=1).values
    y=df['target'].values
    
    #scale the feature
    scaler=StandardScaler()
    X_scaled=scaler.fit_transform(X)
    
    #reshape
    X_rnn=X_scaled.reshape((X_scaled.shape[0],1,X_scaled.shape[1]))
    
    X_train, X_test, y_train, y_test = train_test_split(X_rnn, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test, scaler
    