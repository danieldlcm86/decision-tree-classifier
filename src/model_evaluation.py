def evaluate_model(model, X_test, y_test):
    from sklearn.metrics import accuracy_score
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy