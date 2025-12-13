import json
import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


# -------------------- ÉTAPE 1 --------------------
def collecter_avis():
    avis_clients = [
        "Le repas était délicieux, service impeccable !",
        "Trop cher pour la qualité proposée.",
        "Ambiance sympa mais les plats manquaient de saveur.",
        "Je recommande vivement, surtout les desserts !",
        "Serveur désagréable et attente interminable.",
        "Correct sans plus, rien d’exceptionnel.",
    ]

    avis_clients.extend([
        "Un service tellement rapide que j’ai eu le temps de relire tout le menu trois fois.",
        "Les plats étaient tièdes, mais au moins ça allait avec l’ambiance glaciale.",
        "Une expérience inoubliable… mais pas pour les bonnes raisons.",
        "On nous promettait un festin, on a surtout eu la faim au ventre.",
        "Cuisine correcte, mais rien qui casse trois pattes à un canard."
    ])

    os.makedirs("data", exist_ok=True)
    with open("data/avis_bruts.txt", "w", encoding="utf-8") as f:
        for i, avis in enumerate(avis_clients, 1):
            f.write(f"{i}. {avis}\n")

    print(f"✅ {len(avis_clients)} avis collectés -> data/avis_bruts.txt")


# -------------------- ÉTAPE 2 --------------------
def etiqueter_manuel():
    print("\n" + "=" * 50)
    print("ÉTIQUETAGE MANUEL - Analyse de Sentiments")
    print("=" * 50)

    with open("data/avis_bruts.txt", "r", encoding="utf-8") as f:
        avis = [ligne.split(". ", 1)[1].strip() for ligne in f if ". " in ligne]

    sentiments = {
        "1": {"label": "negatif", "emoji": "😡"},
        "2": {"label": "neutre",  "emoji": "😐"},
        "3": {"label": "positif", "emoji": "😄"}
    }

    annotations = []
    for idx, avis_texte in enumerate(avis, 1):
        print(f"\n[{idx}/{len(avis)}] {avis_texte}")
        choix = input("Ton annotation (1/2/3) : ").strip()
        while choix not in sentiments:
            print("Choix invalide. Tape 1, 2 ou 3.")
            choix = input("Ton annotation (1/2/3) : ").strip()

        annotations.append({
            "id": idx,
            "texte": avis_texte,
            "sentiment": sentiments[choix]["label"],
            "emoji": sentiments[choix]["emoji"]
        })

    os.makedirs("data", exist_ok=True)
    with open("data/avis_etiquetes.json", "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(f"\n✅ {len(annotations)} annotations -> data/avis_etiquetes.json")


# -------------------- ML (petit modèle démo) --------------------
def entrainer_modele_demo():
    train_texts = ["j'adore", "parfait", "génial", "je déteste", "horrible", "nul"]
    train_labels = ["positif", "positif", "positif", "negatif", "negatif", "negatif"]

    vectorizer = CountVectorizer()
    X_train = vectorizer.fit_transform(train_texts)

    model = MultinomialNB()
    model.fit(X_train, train_labels)

    return vectorizer, model


# -------------------- ÉTAPE 4 --------------------
def creer_dataset_final():
    with open("data/avis_etiquetes.json", "r", encoding="utf-8") as f:
        manuelles = json.load(f)

    auto = []  # plus tard tu rempliras avec des prédictions + confiance

    # fusion (manuel prioritaire)
    dataset_final = []
    for ann in manuelles:
        ann = ann.copy()
        ann["source"] = "manuelle"
        ann["qualite"] = "haute"
        dataset_final.append(ann)

    df = pd.DataFrame(dataset_final)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/dataset_final.csv", index=False, encoding="utf-8")

    print("✅ dataset_final.csv créé :", len(df), "lignes")


# -------------------- SPLIT --------------------
def split_train_test():
    df = pd.read_csv("data/dataset_final.csv")

    # ⚠️ si dataset trop petit, stratify peut casser
    counts = df["sentiment"].value_counts()
    if (counts < 2).any():
        print("⚠️ Dataset trop petit pour stratify (au moins une classe < 2). Split sans stratify.")
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    else:
        train_df, test_df = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df["sentiment"]
        )

    print(f"Train : {len(train_df)}")
    print(f"Test  : {len(test_df)}")


# -------------------- MODE EXPERT --------------------
def mode_expert():
    df = pd.read_csv("data/dataset_final.csv")
    vectorizer, model = entrainer_modele_demo()

    nouvelles_phrases = [
        "Le chef est un artiste",
        "Je me suis senti arnaqué",
        "Assez bon dans l’ensemble"
    ]

    corrections = []

    for phrase in nouvelles_phrases:
        X_phrase = vectorizer.transform([phrase])
        prediction = model.predict(X_phrase)[0]

        print(f"\nPhrase : {phrase}")
        print(f"Modèle : {prediction}")

        reponse = input("Correct ? (o=oui, n=non, p=partiellement) : ").strip().lower()
        if reponse in ("n", "p"):
            vrai_sentiment = input("Vrai sentiment ? (positif/negatif/neutre) : ").strip().lower()
            while vrai_sentiment not in ("positif", "negatif", "neutre"):
                vrai_sentiment = input("Vrai sentiment ? (positif/negatif/neutre) : ").strip().lower()

            corrections.append({
                "texte": phrase,
                "sentiment": vrai_sentiment,
                "prediction": prediction,
                "source": "correction_expert",
                "qualite": "haute"
            })

    if corrections:
        df_corrections = pd.DataFrame(corrections)
        df_ameliore = pd.concat([df, df_corrections], ignore_index=True)
        df_ameliore.to_csv("data/dataset_ameliore.csv", index=False, encoding="utf-8")
        print("✅ Sauvegardé : data/dataset_ameliore.csv")
    else:
        print("\nAucune correction à ajouter.")


# Exercice 8.1 : Annotation Manuelle
def exercice_annotation():
    
    
    phrases = [
        "Incroyable ! Meilleur restaurant de ma vie",
        "Service lent mais nourriture correcte",
        "Je ne reviendrai JAMAIS ici",
        "Dans l’ensemble, acceptable",
        "Le gâteau au chocolat était à tomber par terre"
    ]

    corrections = {
        1: "positif",
        2: "neutre",
        3: "negatif",
        4: "neutre",
        5: "positif"
    }

    print("\nCORRECTION – EXERCICE 8.1 : ANNOTATION MANUELLE\n")

    for i, phrase in enumerate(phrases, 1):
        print(f"{i}. {phrase}")
        print(f"   → sentiment attendu : {corrections[i]}\n")


# 8.2 Exercice 2 : Amélioration du Lexique

class EtiqueteurRegles:
    def __init__(self):
        self.mots_positifs = {
            "bon": 1,
            "super": 2,
            "excellent": 3,

            #  mots positifs ajoutés
            "délicieux": 2,
            "parfait": 3,
            "génial": 2
        }

        self.mots_negatifs = {
            "mauvais": 2,
            "nul": 2,
            "horrible": 3,

            #  mots négatifs ajoutés
            "cher": 1,
            "désagréable": 2,
            "catastrophique": 3
        }

    def analyser(self, texte):
        score = 0
        texte = texte.lower()

        for mot, poids in self.mots_positifs.items():
            if mot in texte:
                score += poids

        for mot, poids in self.mots_negatifs.items():
            if mot in texte:
                score -= poids

        if score >= 2:
            return "positif"
        elif score <= -2:
            return "negatif"
        else:
            return "neutre"
# test les etiquettes
etiqueteur = EtiqueteurRegles()

tests = [
    "Un repas délicieux et un service parfait",
    "Service désagréable et prix trop cher",
    "Correct mais rien de génial"
]

for t in tests:
    print(t, "→", etiqueteur.analyser(t))

# 9.2 Vérification de la Qualité
# 9.2 Vérification de la Qualité

import pandas as pd

def verifier_qualite_dataset(df):
    """
    Vérifie la qualité d'un dataset d'analyse de sentiments.
    Retourne une liste de problèmes détectés.
    """
    problemes = []

    # 1. Vérifier les valeurs manquantes
    if df.isnull().any().any():
        problemes.append("Valeurs manquantes détectées")

    # 2. Vérifier la distribution des classes
    distribution = df["sentiment"].value_counts(normalize=True)
    if distribution.min() < 0.1:  # moins de 10% dans une classe
        problemes.append(
            f"Classe sous-représentée : {distribution.idxmin()}"
        )

    # 3. Vérifier les doublons
    doublons = df.duplicated(subset=["texte"]).sum()
    if doublons > 0:
        problemes.append(f"{doublons} doublons détectés")

    # 4. Vérifier la longueur des textes
    if df["texte"].str.len().min() < 3:
        problemes.append("Textes trop courts détectés")

    return problemes


#  UTILISATION DE LA FONCTION
df = pd.read_csv("data/dataset_final.csv")

problemes = verifier_qualite_dataset(df)

if problemes:
    print("⚠️ Problèmes détectés dans le dataset :")
    for p in problemes:
        print("-", p)
else:
    print("Dataset de bonne qualité")


# -------------------- POINT D'ENTRÉE --------------------
if __name__ == "__main__":
    # ✅ Choisis UNE seule ligne à exécuter (commente les autres)
    # collecter_avis()
    # etiqueter_manuel()
    # creer_dataset_final()
    #split_train_test()
    #mode_expert()
    #exercice_annotation()
    #EtiqueteurRegles()
    verifier_qualite_dataset()