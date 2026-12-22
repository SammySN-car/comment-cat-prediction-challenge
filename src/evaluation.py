from sklearn.metrics import f1_score, classification_report


def evaluate(y_true, y_pred, average='macro'):
    return f1_score(y_true, y_pred, average=average)


def print_report(y_true, y_pred):
    print(classification_report(y_true, y_pred))
