import pandas as pd
import numpy as np
from random import randint, choice
from datetime import datetime, timedelta

# Paramètres
nb_chantiers = 20
lignes = ['A', 'B', 'C', 'D', 'E']

data = []

for i in range(1, nb_chantiers+1):
    nb_lignes = randint(1,2)  # certains chantiers peuvent avoir plusieurs lignes
    for _ in range(nb_lignes):
        ligne = choice(lignes)
        date_debut = datetime(2023, randint(1, 6), randint(1, 28))
        # date_fin peut être incohérente
        delta_days = randint(-5, 60)  # certains chantiers auront date_fin < date_debut
        date_fin = date_debut + timedelta(days=delta_days)
        cout_prevu = randint(50000, 300000)
        # coût réel parfois manquant ou différent
        cout_reel = cout_prevu + randint(-20000, 50000) if choice([True, False, True]) else None
        # créer quelques valeurs manquantes
        if choice([True, False, False]):
            date_debut = None
        if choice([True, False, False]):
            ligne = None
        data.append([i, ligne, date_debut, date_fin, cout_prevu, cout_reel])

# Créer DataFrame
df = pd.DataFrame(data, columns=['chantier_id', 'ligne', 'date_debut', 'date_fin', 'cout_prevu', 'cout_reel'])

# Sauvegarder CSV
df.to_csv('chantier_snc.csv', index=False)

print("Fichier 'chantier_snc.csv' généré avec succès !")
df.head(10)
