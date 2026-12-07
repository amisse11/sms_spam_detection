# Détection des SMS indésirables (spam)

Projet de l'évaluation sommative 3 du cours **030513 IFM, Intelligence artificielle appliquée au prétraitement des données** (Collège La Cité, automne 2026, Prof. Nadjate Saïdani).

Présentation : 16 décembre 2026.

## Équipe et répartition du travail

| Partie                                         | Notebook                            | Responsable     |
| ---------------------------------------------- | ----------------------------------- | --------------- |
| Environnement de travail                       | 00_installation_environnement.ipynb | Misse, Anthony  |
| 1. Exploration et préparation des données      | 01_exploration_preparation.ipynb    | Blonde Béatrice |
| 2. Prétraitement des données textuelles        | 02_pretraitement_texte.ipynb        | Blonde Béatrice |
| 3. Représentation numérique avec TF-IDF        | 03_representation_tfidf.ipynb       | Gouater, Rene   |
| 4. Extraction de caractéristiques avec BERT    | 04_extraction_bert.ipynb            | Gouater, Rene   |
| 5. Réduction de dimension avec un autoencodeur | 05_autoencodeur.ipynb               | Essomba, Martin |
| 6. Classification des SMS                      | 06_classification.ipynb             | Misse, Anthony  |
| 7. Comparaison et interprétation des résultats | 07_comparaison_resultats.ipynb      | Essomba, Martin |

## Objectif

- Détecter les SMS indésirables avec le jeu de données **SMS Spam Collection** : 5 574 SMS en anglais, classés ham (normal) ou spam.
- Comparer trois façons de transformer les SMS en nombres, avec le même algorithme de classification :
    - **TF-IDF** : un poids pour chaque mot du vocabulaire ;
    - **BERT** : un vecteur de 768 nombres par SMS, calculé par un modèle préentraîné ;
    - **Autoencodeur** : une version compressée des vecteurs BERT (32 nombres).

## Aperçu des résultats

Même algorithme pour les trois représentations : régression logistique, évaluée sur 1 035 SMS de test (131 spams).

| Représentation | Caractéristiques | F1    | Rappel | Précision | Temps de préparation             |
| -------------- | ---------------- | ----- | ------ | --------- | -------------------------------- |
| TF-IDF         | 5 944            | 0,939 | 0,947  | 0,932     | 0,14 s                           |
| BERT           | 768              | 0,951 | 0,954  | 0,947     | 813,3 s                          |
| Autoencodeur   | 32               | 0,904 | 0,969  | 0,847     | 851,6 s (dont 813,3 s pour BERT) |

Temps mesurés sur notre ordinateur, sans carte graphique.

- **BERT** donne les meilleurs résultats et fait le moins d'erreurs : 6 spams manqués et 7 vrais messages bloqués. Mais il est très lent sans carte graphique.
- **TF-IDF** est presque aussi bon, et des milliers de fois plus rapide.
- **L'autoencodeur** garde de bons résultats avec seulement 32 nombres par SMS. Il trouve le plus de spams (127 sur 131), mais il bloque aussi plus de vrais messages (23).
- Les termes qui annoncent le plus un spam sont les numéros de téléphone, les montants d'argent, les liens, et des mots comme call, free ou win.

## Recommandations

- **Pour un filtre simple et rapide :** utiliser TF-IDF avec la régression logistique. Le résultat est très bon pour un coût de calcul très faible.
- **Si la qualité est la priorité et qu'on a une carte graphique :** utiliser BERT, qui bloque le moins de vrais messages.
- **L'autoencodeur** est intéressant seulement si la mémoire est limitée. Comme il a besoin de BERT, il ne fait pas gagner de temps.
- **Pistes d'amélioration :**
    - ajuster le seuil de décision pour bloquer moins de vrais messages ;
    - garder certains mots vides (you, your, now) pour TF-IDF ;
    - entraîner BERT directement sur nos SMS (fine-tuning) ;
    - tester le modèle sur des SMS plus récents (le jeu de données a été publié en 2011).

## Organisation du dossier

```
Projet IA UA3/
├── README.md
├── requirements.txt
├── consignes/ : énoncé du projet (PDF)
├── ressources_cours/ : cours et TP utilisés comme référence
├── donnees/
│   ├── brutes/ : sms+spam+collection.zip (UCI Machine Learning Repository)
│   ├── preparees/ : SMS préparés et prétraités (notebooks 01 et 02)
│   └── caracteristiques/ : matrices TF-IDF, vecteurs BERT, représentations latentes (notebooks 03 à 05)
├── notebooks/ : un notebook par partie, à exécuter dans l'ordre
├── modeles/ : vectoriseur TF-IDF, autoencodeur, encodeur et normaliseur
├── resultats/ : scores et temps de calcul (fichiers JSON et CSV)
├── figures/ : graphiques créés par les notebooks
└── presentation/ : présentation PowerPoint
```

Certains dossiers ne sont pas publiés sur GitHub :
- consignes et ressources_cours : ce sont les documents de la professeure ;
- donnees/preparees, donnees/caracteristiques et modeles : ils sont recréés quand on exécute les notebooks.

## Ordre d'exécution

Chaque notebook utilise les fichiers créés par les notebooks précédents. Il faut donc les exécuter dans l'ordre, depuis le dossier notebooks :

1. 00_installation_environnement.ipynb : vérifie les librairies, installe celles qui manquent et télécharge les ressources de NLTK.
2. 01_exploration_preparation.ipynb
3. 02_pretraitement_texte.ipynb
4. 03_representation_tfidf.ipynb
5. 04_extraction_bert.ipynb : télécharge le modèle BERT la première fois (environ 440 Mo). Sans carte graphique, l'extraction prend environ 15 minutes.
6. 05_autoencodeur.ipynb
7. 06_classification.ipynb
8. 07_comparaison_resultats.ipynb

## Environnement

- Python 3.11 ou plus récent, avec les librairies de requirements.txt. Le notebook 00 installe celles qui manquent.
- Si pandas 1.x est installé, on garde numpy 1, car pandas 1.x ne fonctionne pas avec numpy 2.
- Keras utilise PyTorch comme moteur de calcul. PyTorch est déjà nécessaire pour BERT : une seule librairie de calcul est donc installée.
- Une carte graphique n'est pas obligatoire.

## Choix techniques principaux

- **Préparation :** suppression des 403 doublons et séparation train / test (80 / 20) qui garde la même part de spam.
- **Prétraitement :** minuscules, mots de remplacement (lien, montant, numtel, nombre), tokenisation par mot, lemmatisation et retrait des mots vides.
- **TF-IDF :** mots seuls et paires de mots, présents dans au moins 2 SMS du train.
- **BERT :** modèle bert-base-uncased, et moyenne des vecteurs des tokens pour avoir un vecteur par SMS.
- **Autoencodeur :** Keras, architecture 768 >> 256 >> 128 >> 32 >> 128 >> 256 >> 768, erreur MSE, optimiseur Adam et arrêt précoce.
- **Classification :** régression logistique avec class_weight="balanced", avec les mêmes réglages pour les trois représentations.

Les justifications détaillées sont dans chaque notebook.

## Données

- Source : [SMS Spam Collection, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- Référence : Almeida, T. A., Gómez Hidalgo, J. M. et Yamakami, A. (2011). Contributions to the Study of SMS Spam Filtering: New Collection and Results. Proceedings of the 2011 ACM Symposium on Document Engineering (DOCENG'11).
