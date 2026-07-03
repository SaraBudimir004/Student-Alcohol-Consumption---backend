# Student Alcohol Consumption- Backend

## Opis
Backend dio projekta Student Alcohol Consumption napravljen u Flasku.

Služi kao API koji povezuje modele strojnog učenja s frontend aplikacijom.

Projekt koristi:
- regresijski model (predviđa ocjenu učenika)
- klasifikacijski model (predviđa prolaz/pad)
- risk score analiza

Modeli su trenirani na Kaggle datasetu *Student Alcohol Consumption*.

---

## Tehnologije
- Python 3.10
- Flask
- Pandas
- Scikit-learn
- Joblib

---

## Pokretanje

### 1. Virtualno okruženje
python -m venv venv

### 2. Aktivacija
Windows:
.\.venv\Scripts\activate

### 3. Instalacija
pip install -r requirements.txt

### 4. Pokretanje servera
python main.py

Backend radi na:
http://127.0.0.1:5000

---

## API endpointovi

- /api/predict/modelA → predviđanje ocjene
- /api/predict/modelB → lifestyle model
- /api/predict/classification → prolaz/pad
- /api/risk-score → rizik učenika

---

## Napomena
Frontend dio projekta nalazi se u zasebnom repozitoriju i pokreće se odvojeno.

Backend se uvijek pokreće prvi jer frontend ovisi o API-ju.