
""")

# 2. ARCHITECTURE CNN
st.en-tête("2. Architecture du modèle CNN")

st.Markdown("""
Le modèle utilise un réseau de neurones convolutifs (CNN).

Principales étapes :

1. Image RVB redimensionnée en 128 × 128 pixels.
2. Couches convolutives pour extraire les caractéristiques.
3. Normalisation des lots et fonctions ReLU.
4. MaxPooling pour réduire les dimensions.
5. Mise en commun moyenne mondiale.
6. Dropout pour limiter le surapprentissage.
7. Couche Dense avec activation sigmoïde pour la classification binaire.
""")

# 3. PERFORMANCES
st.en-tête("3. Performances expérimentales")

st.Markdown("""
Les résultats ci-dessous correspondant aux évaluations
expérimentales obtenues précédemment sur le jeu de test.
""")

col1,col2 = st.colonnes(2)

avec col1:
    st.sous-titre("CNN 1")
    st.métrique("Exactitude (Précision)","≈ 60 %")
    st.métrique("Macro score F1","≈ 0,58")

avec col2:
    st.sous-titre("CNN 2")
    st.métrique("Exactitude (Précision)","79,95 %")
    st.métrique("Macro score F1","≈ 0,69")

st.avertissement(
    "Ces résultats sont expérimentaux. La classe 1 reste moins "
    "bien reconnu que la classe 0. Les performances ne permettent "
    "pas une utilisation clinique."
)

# 4. CLASSIFICATION
st.en-tête("4. Tester le modèle CNN")

@st.ressource_cache
def load_model():
    retour tf.keras.modèles.load_model(
        "/content/cnn_dermatoscopie.keras"
    )

modèle = load_model()

fichier_téléchargé = st.Téléchargeur de fichiers(
    "Choisir une image dermatoscopique",
    type=["jpg","jpeg","png"]
)

si fichier_téléchargé est pas Aucun:

    image = Image.ouvrir(fichier_téléchargé).convertir("RGB")

    col1,col2 = st.colonnes(2)

    avec col1:
        st.image(
            image,
            légende="Image sélectionnée",
            use_container_width=Vrai
        )

    image_resized = image.redimensionner((128,128))
    tableau_image = np.tableau(image_resized)/ 255.0
    tableau_image = np.expand_dims(tableau_image,axe=0)

    prédiction = flottant(
        modèle.prédire(tableau_image,verbeux=0)[0][0]
    )

    seuil = 0.4

    avec col2:
        st.sous-titre("Résultat du classement")

        st.métrique(
            "Score de sortie du modèle",
            f"{prédiction:.4f}"
        )

        si prédiction >= seuil:
            st.avertissement("Classe prédite : 1")

            st.Markdown("""
            **Catégories associées :**

            - MEL : Mélanomes
            - BCC : Carcinomes basocellulaires
            - AKIEC : Kératoses actiniques et carcinomes intraépidermiques
            """)

        sinon:
            st.succès("Classe prédite : 0")

            st.Markdown("""
            **Catégories associées :**

            - NV : Nævus mélanocytaires
            - BKL : Lésions kératosiques bénignes
            - DF : Dermatofibromes
            - VASC : Lésions vasculaires
            """)

    st.légende(
        "Le score affiché est une sortie du modèle et ne constitue "
        "pas une probabilité médicale calibrée."
    )

# PIED DE PAGE
st.séparateur()

st.légende(
    "Projet académique de classification binaire par Deep Learning. "
    "Les prédictions sont expérimentales et ne constituant pas"
    "un diagnostic médical."
)
