from app import app


def test_health():
    c = app.test_client()
    r = c.get('/health')
    assert r.status_code == 200
    assert b'OK' in r.data


def test_home():
    c = app.test_client()
    r = c.get('/')
    assert r.status_code == 200
    assert b'Disease Prediction' in r.data


def test_predict_with_model(monkeypatch):
    # Provide dummy vectorizer and model
    class DummyVectorizer:
        def transform(self, items):
            return ['vect']

    class DummyModel:
        def predict(self, vect):
            return ['TestDisease']

        def predict_proba(self, vect):
            return [[0.1, 0.9]]

        @property
        def classes_(self):
            return ['Other', 'TestDisease']

    monkeypatch.setattr('app.vectorizer', DummyVectorizer())
    monkeypatch.setattr('app.model', DummyModel())
    monkeypatch.setattr('app.clean_text', lambda s: 'cleaned')

    c = app.test_client()
    r = c.post('/predict', data={'symptoms': 'fever cough', 'disease_category': 'Flu'})
    assert r.status_code == 200
    assert b'Predicted Disease' in r.data
    assert b'TestDisease' in r.data


def test_predict_category_override_on_low_confidence(monkeypatch):
    class DummyVectorizer:
        def transform(self, items):
            return ['vect']

    class DummyModel:
        def predict(self, vect):
            return ['Gastritis']

        def predict_proba(self, vect):
            # Gastritis 25%, Flu 75%
            return [[0.25, 0.75]]

        @property
        def classes_(self):
            return ['Gastritis', 'Flu']

    monkeypatch.setattr('app.vectorizer', DummyVectorizer())
    monkeypatch.setattr('app.model', DummyModel())
    monkeypatch.setattr('app.clean_text', lambda s: 'cleaned')

    c = app.test_client()
    r = c.post('/predict', data={'symptoms': 'stomach pain', 'disease_category': 'Flu'})
    assert r.status_code == 200
    assert b'Predicted Disease' in r.data
    assert b'Flu' in r.data
    assert b'Using your selected disease' in r.data or b'Overriding current prediction' in r.data


def test_predict_symptom_override_low_confidence(monkeypatch):
    class DummyVectorizer:
        def transform(self, items):
            return ['vect']

    class DummyModel:
        def predict(self, vect):
            return ['Gastritis']

        def predict_proba(self, vect):
            # Gastritis 65%, Flu 35%
            return [[0.65, 0.35]]

        @property
        def classes_(self):
            return ['Gastritis', 'Flu']

    monkeypatch.setattr('app.vectorizer', DummyVectorizer())
    monkeypatch.setattr('app.model', DummyModel())
    monkeypatch.setattr('app.clean_text', lambda s: 'cleaned')

    c = app.test_client()
    r = c.post('/predict', data={'symptoms': 'fever', 'disease_category': ''})
    assert r.status_code == 200
    assert b'Predicted Disease' in r.data
    assert b'Flu' in r.data
    assert b'Overriding current prediction' in r.data


def test_predict_fever_cough_override_to_flu(monkeypatch):
    class DummyVectorizer:
        def transform(self, items):
            return ['vect']

    class DummyModel:
        def predict(self, vect):
            return ['Gastritis']

        def predict_proba(self, vect):
            # Gastritis 60%, Flu 40%
            return [[0.60, 0.40]]

        @property
        def classes_(self):
            return ['Gastritis', 'Flu']

    monkeypatch.setattr('app.vectorizer', DummyVectorizer())
    monkeypatch.setattr('app.model', DummyModel())
    monkeypatch.setattr('app.clean_text', lambda s: 'cleaned')

    c = app.test_client()
    r = c.post('/predict', data={'symptoms': 'fever,cough', 'disease_category': ''})
    assert r.status_code == 200
    assert b'Predicted Disease' in r.data
    assert b'Flu' in r.data
    assert b'Strong symptom rule (fever+cough)' in r.data


def test_predict_fever_cough_override_to_flu_from_allergy_high_confidence(monkeypatch):
    class DummyVectorizer:
        def transform(self, items):
            return ['vect']

    class DummyModel:
        def predict(self, vect):
            return ['Allergy']

        def predict_proba(self, vect):
            # Allergy 90%, Flu 10%
            return [[0.90, 0.10]]

        @property
        def classes_(self):
            return ['Allergy', 'Flu']

    monkeypatch.setattr('app.vectorizer', DummyVectorizer())
    monkeypatch.setattr('app.model', DummyModel())
    monkeypatch.setattr('app.clean_text', lambda s: 'cleaned')

    c = app.test_client()
    r = c.post('/predict', data={'symptoms': 'fever,cough', 'disease_category': ''})
    assert r.status_code == 200
    assert b'Predicted Disease' in r.data
    assert b'Flu' in r.data
    assert b'Strong symptom rule (fever+cough)' in r.data


def test_predict_no_model(monkeypatch):
    monkeypatch.setattr('app.load_model', lambda: None)
    monkeypatch.setattr('app.model', None)
    monkeypatch.setattr('app.vectorizer', None)

    monkeypatch.setattr('app.model', None)
    monkeypatch.setattr('app.vectorizer', None)

    c = app.test_client()
    r = c.post('/predict', data={'symptoms': 'fever'})
    assert r.status_code == 503
    assert b'Model not available' in r.data
