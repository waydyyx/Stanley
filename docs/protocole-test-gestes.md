# Protocole de test des gestes — Stanley (étape 1)

Objectif : vérifier sur **votre** caméra et avec **votre** main que les deux
gestes essentiels du MVP sont fiables avant de construire l'assistant vocal.

## Préparation

1. Placez-vous à **50–80 cm** de la caméra EMEET PIXY, de préférence avec un
   éclairage de face (pas de contre-jour).
2. Fermez Stanley s'il est déjà lancé (le script ouvre la caméra pour lui).
3. Lancez le test :

```powershell
.venv\Scripts\python.exe scripts\test_gestes.py
```

Options : `--essais 10` (nombre d'essais par geste) et `--repos 5` (durée en
secondes de la phase de repos).

Le script affiche des consignes et émet des **bips** : un bip grave signale le
début d'un essai, un bip aigu signale une réussite, un bip grave long un échec.

## Déroulement

| Phase | Consigne | Ce qui est mesuré |
|---|---|---|
| 0. Repos (5 s) | Ne montrez aucune main | Nombre de faux déclenchements |
| 1. Main ouverte (10 essais) | Au bip : main ouverte, **paume face caméra**, doigts écartés, ~1 s, puis relâchez | Détection (≥ 95 %), latence de confirmation |
| 2. Pincement (10 essais) | Menu ouvert. Au bip : joignez pouce et index, maintenez ~0,6 s, puis rouvrez la main | Détection (≥ 95 %), latences, nombre de sélections réellement déclenchées |
| 3a. Fermeture par poing | Faites un **poing fermé** et maintenez ~0,7 s | Le menu se ferme |
| 3b. Fermeture main retirée | Montrez brièvement la main puis retirez-la du cadre | Le menu se ferme après ~1,2 s |

> Astuce : pour le pincement, gardez la main orientée vers la caméra et
> approchez le pouce de l'index sans plier les autres doigts (un pincement avec
> la main de profil peut sortir de la zone de détection).

## Seuils d'acceptation (verdict du rapport)

| Indicateur | Seuil |
|---|---|
| Détection main ouverte | ≥ 95 % des essais |
| Détection pincement | ≥ 95 % des essais |
| Faux déclenchements en phase de repos | < 1 par minute |
| Cadence d'analyse | ≥ 24 analyses/s |
| Latence de traitement (caméra → événement, p95) | < 100 ms |
| Fermeture par poing | obligatoire |
| Fermeture par main retirée | obligatoire |

La **latence de confirmation** (≈ 180 ms pour la main ouverte, ≈ 150 ms pour le
pincement) est volontaire : c'est la durée de maintien qui empêche les faux
déclenchements. Elle est rapportée à titre indicatif, pas comme un échec.

Avec 10 essais par geste, un taux ≥ 95 % impose 10/10 ; pour 20 essais, il faut
au moins 19/20 (`--essais 20`).

## Rapport

Le rapport est enregistré dans :

```
data/rapports/rapport-gestes-AAAAMMJJ-HHMMSS.md
```

Il contient le tableau des mesures, le verdict global et la configuration des
seuils utilisée. **Aucune image ni capture vidéo n'est enregistrée.**

## En cas de résultat NON CONFORME

- **Main ouverte non détectée** : vérifiez que la paume est bien tournée vers
  la caméra (l'option « Paume exigée » peut être décochée dans Diagnostic pour
  tester), que les 4 doigts sont tendus, et que la main est dans le cadre.
- **Pincement trop dur à déclencher** : dans le panneau Diagnostic de
  l'interface, augmentez légèrement « Entrée » (ex. 0,32) et « Sortie »
  (ex. 0,42), appliquez, puis relancez le test.
- **Pincement déclenché pour un doigt replié** : diminuez « Entrée » (ex. 0,24).
- **Faux déclenchements** : éloignez les mains du cadre pendant la phase de
  repos, évitez les mains qui passent rapidement, ou cochez « Paume exigée ».
- **Main gauche/droite inversée** : cochez « Inverser gauche/droite ».
- **Caméra lente** : fermez les applications gourmandes ; la cadence cible est
  de 30 analyses/s.

Joignez le rapport Markdown lors de votre retour : il servira à ajuster les
seuils par défaut de l'étape suivante.
