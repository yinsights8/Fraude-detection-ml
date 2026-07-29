from imblearn.under_sampling import RandomUnderSampler


def balance_undersample(X_train, y_train, random_state=42):
    rus = RandomUnderSampler(random_state=random_state)
    X_train_bal, y_train_bal = rus.fit_resample(X_train, y_train)
    return X_train_bal, y_train_bal
