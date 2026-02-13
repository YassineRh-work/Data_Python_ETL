import pandas as pd
import numpy as np

# Données simulées pannes signal ferroviaire (timestamps ISO)
data_pannes = pd.Series([
    '2025-01-01 08:00', '2025-01-15 14:30', '2025-02-10 09:15',
    '2025-03-05 16:45', '2025-03-20 11:20', '2025-04-12 13:10'
], dtype='datetime64[ns]')

# Calcul MTBF
deltas = data_pannes.diff().dropna()  # Intervalles
mtbf_heures = deltas.dt.total_seconds() / 3600
mtbf_moyen = mtbf_heures.mean()  # ~400h ici

#print("MTBF:", round(mtbf_moyen, 1), "heures")
#print("Intervalles (h):", mtbf_heures.tolist())

# Autres RAMS (période annuelle 8760h)
temps_arret_total = 120  # h
disponibilite = ((8760 - temps_arret_total) / 8760) * 100  # 98.63%
mttr = 4.5  # h moyen réparation
#print("Disponibilité:", round(disponibilite, 2), "%")
#print("MTTR:", mttr, "heures")

#########################################Exercices
a = np.array([1200, 1500, 1700, 1300, 1800, 2100, 1900, 2200, 2000, 2300, 2400, 2500])
moy = np.mean(a)
print(moy)
print(np.max(a))
print(np.argmax(a))
print(np.std(a))

data = [['Alice',25, 'Paris',150],['Bob',30, 'Lyon ',200],['Claire',28, 'Marseille ',120],['David',35, 'Bordeaux ',300] ]
df = pd.DataFrame(data, columns=['nom', 'age', 'ville', 'dépenses'])
print(df)
age = df['age'].mean()
print(age)
indice = df['dépenses'].idxmax()
print(indice)
client_max = df.loc[indice]
print(client_max)
filtre = (df['ville'] == 'Paris') | (df['dépenses'] > 150)
clients_filtres = df[filtre]
print(clients_filtres)
print(filtre)

b = np.array([18, 20, -999, 22, 19, 21, -999], dtype = float)
b[ b == -999] = np.nan
print(b)
serie = pd.Series(b)
print(serie)
print(serie.mean())
print(np.nanmean(b))

data = {
    'eleve' : ['Julien','Marie','Pierre', 'Sophie'],
    'maths' : [15,18,10,14],
    'physique' : [12,17,13,15],
    'chimie' : [14,16,11,13]
}
df2 = pd.DataFrame(data)
print(df2)
df2['moyenne'] = df2[['maths','physique','chimie']].mean(axis=1)
print(df2)
ind = df2['moyenne'].idxmax()
best = df2.loc[ind]
print(best)

filter_math = df2['maths']>14
eleve = df2[filter_math]
print(eleve)
print(filter_math)

employes_data = {
    'ID': [1, 2, 3],
    'Nom': ['Alice', 'Bob', 'Claire'],
    'Département': ['Marketing', 'Ventes', 'RH']
}
df_employes = pd.DataFrame(employes_data)

# DataFrame Salaires
salaires_data = {
    'ID': [1, 2, 3],
    'Salaire (€)': [3000, 3200, 3500]
}
df_salaires = pd.DataFrame(salaires_data)

df_fusionne = pd.merge(df_employes, df_salaires, on='ID')
print(df_fusionne)
salaire_moyen_dept = df_fusionne.groupby('Département')['Salaire (€)'].mean()
print(salaire_moyen_dept)
max_min = df_fusionne.groupby('Département')['Salaire (€)'].agg(['max', 'min'])
print("Salaire max/min:\n", max_min)
nb_moy = df_fusionne.groupby('Département').agg({
    'Salaire (€)': ['mean', 'count']
})
print("\nNombre et moyenne:\n", nb_moy)