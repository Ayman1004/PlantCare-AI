import traceback
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from datetime import datetime
from io import BytesIO
import matplotlib.cm as matplotlib_cm

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as PDFImage,
    Table,
    TableStyle
)
from xml.sax.saxutils import escape


from gradcam import generate_gradcam
from database import init_db, add_analysis, get_analyses, clear_analyses


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PlantCare AI",
    page_icon="🌿",
    layout="wide"
)

init_db()


# ==========================================
# 2. CHARGEMENT DU MODELE
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "best_mobilenet_model.keras",
        compile=False
    )


try:
    model = load_model()
    model_loaded = True

except Exception as e:
    model_loaded = False
    model = None
    st.error(f"Erreur lors du chargement du modèle : {e}")


# ==========================================
# 3. LES 10 CLASSES
# ==========================================

CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]


# Seuil de confiance : en dessous de cette valeur,
# le résultat est présenté comme incertain.
CONFIDENCE_THRESHOLD = 60.0


# ==========================================
# 4. GENERATION DE L'IMAGE GRAD-CAM
# ==========================================

def create_gradcam_overlay(original_image, heatmap):

    heatmap = np.squeeze(heatmap)

    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis],
        (original_image.height, original_image.width)
    ).numpy().squeeze()

    heatmap_resized = np.maximum(heatmap_resized, 0)

    max_value = np.max(heatmap_resized)

    if max_value > 0:
        heatmap_resized /= max_value

    # Application de la palette de couleurs Jet
    colored_heatmap = matplotlib_cm.jet(
        heatmap_resized
    )[..., :3]

    colored_heatmap = (
        colored_heatmap * 255
    ).astype(np.uint8)

    heatmap_image = Image.fromarray(colored_heatmap)

    original_rgb = original_image.convert("RGB")

    overlay = Image.blend(
        original_rgb,
        heatmap_image,
        alpha=0.40
    )

    return heatmap_image, overlay


# ==========================================
# 5. INFORMATIONS SUR LES MALADIES
# ==========================================

DISEASE_INFO = {

    "Tomato___Bacterial_spot": {
        "name": "Tache bactérienne",
        "description": "Une maladie bactérienne qui affecte les feuilles et peut réduire la qualité et la production des tomates.",
        "symptoms": [
            "Petites taches sombres sur les feuilles.",
            "Taches parfois entourées d'une zone jaunâtre.",
            "Dégradation et chute des feuilles."
        ],
        "causes": "Provoquée par des bactéries du genre Xanthomonas. Favorisée par l'humidité, la pluie et les éclaboussures d'eau.",
        "prevention": [
            "Utiliser des semences saines.",
            "Éviter de mouiller les feuilles pendant l'arrosage.",
            "Éliminer les feuilles fortement infectées.",
            "Désinfecter les outils de jardinage."
        ]
    },

    "Tomato___Early_blight": {
        "name": "Alternariose (mildiou précoce)",
        "description": "Une maladie fongique qui touche principalement les feuilles âgées.",
        "symptoms": [
            "Taches brunes avec des anneaux concentriques.",
            "Jaunissement des feuilles inférieures.",
            "Dessèchement progressif du feuillage."
        ],
        "causes": "Provoquée par le champignon Alternaria solani. Favorisée par une humidité élevée.",
        "prevention": [
            "Éviter l'arrosage sur les feuilles.",
            "Supprimer les feuilles infectées.",
            "Respecter l'espacement entre les plants.",
            "Pratiquer la rotation des cultures."
        ]
    },

    "Tomato___Late_blight": {
        "name": "Mildiou",
        "description": "Une maladie grave qui peut se propager rapidement et détruire une grande partie de la culture.",
        "symptoms": [
            "Grandes taches brunes irrégulières.",
            "Zones humides ou nécrosées sur les feuilles.",
            "Duvet blanchâtre possible sous les feuilles."
        ],
        "causes": "Provoqué par Phytophthora infestans. Favorisé par le temps frais et humide.",
        "prevention": [
            "Éviter l'excès d'humidité.",
            "Assurer une bonne circulation de l'air.",
            "Retirer rapidement les parties infectées.",
            "Surveiller régulièrement les plants."
        ]
    },

    "Tomato___Leaf_Mold": {
        "name": "Moisissure des feuilles",
        "description": "Une maladie fongique qui affecte principalement les feuilles.",
        "symptoms": [
            "Taches jaunâtres sur la face supérieure des feuilles.",
            "Moisissure vert olive à brunâtre sous les feuilles.",
            "Dessèchement et chute des feuilles."
        ],
        "causes": "Provoquée par Passalora fulva. Favorisée par une humidité élevée et une mauvaise ventilation.",
        "prevention": [
            "Améliorer la ventilation.",
            "Éviter l'humidité excessive.",
            "Supprimer les feuilles infectées.",
            "Éviter de planter trop près les tomates."
        ]
    },

    "Tomato___Septoria_leaf_spot": {
        "name": "Septoriose",
        "description": "Une maladie fongique qui provoque de nombreuses petites taches sur les feuilles.",
        "symptoms": [
            "Petites taches circulaires avec un centre grisâtre.",
            "Petits points noirs visibles dans les taches.",
            "Jaunissement et chute des feuilles."
        ],
        "causes": "Provoquée par le champignon Septoria lycopersici. Favorisée par l'humidité.",
        "prevention": [
            "Retirer les feuilles atteintes.",
            "Éviter l'arrosage sur le feuillage.",
            "Pratiquer la rotation des cultures.",
            "Maintenir une bonne distance entre les plants."
        ]
    },

    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "name": "Acariens (araignées rouges)",
        "description": "Une infestation d'acariens qui se nourrissent du contenu des cellules des feuilles.",
        "symptoms": [
            "Petits points jaunes ou blancs sur les feuilles.",
            "Présence de fines toiles.",
            "Feuilles jaunissantes et desséchées."
        ],
        "causes": "Provoquée notamment par Tetranychus urticae. Favorisée par les conditions chaudes et sèches.",
        "prevention": [
            "Inspecter régulièrement le dessous des feuilles.",
            "Éviter le stress hydrique.",
            "Éliminer les feuilles fortement infestées.",
            "Favoriser les auxiliaires naturels."
        ]
    },

    "Tomato___Target_Spot": {
        "name": "Tache cible",
        "description": "Une maladie fongique qui provoque des lésions circulaires sur les feuilles.",
        "symptoms": [
            "Taches brunes circulaires.",
            "Présence d'anneaux concentriques.",
            "Jaunissement et chute des feuilles."
        ],
        "causes": "Provoquée par Corynespora cassiicola. Favorisée par une humidité élevée.",
        "prevention": [
            "Éviter de mouiller le feuillage.",
            "Retirer les parties infectées.",
            "Améliorer la circulation de l'air.",
            "Pratiquer la rotation des cultures."
        ]
    },

    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "name": "Virus de l'enroulement jaune des feuilles",
        "description": "Une maladie virale qui perturbe la croissance de la plante et peut réduire la production.",
        "symptoms": [
            "Enroulement des feuilles vers le haut.",
            "Jaunissement des jeunes feuilles.",
            "Croissance ralentie et plante rabougrie."
        ],
        "causes": "Provoquée par le TYLCV, principalement transmis par les aleurodes.",
        "prevention": [
            "Surveiller et contrôler les aleurodes.",
            "Utiliser des plants sains.",
            "Éliminer les plantes infectées.",
            "Utiliser des variétés résistantes."
        ]
    },

    "Tomato___Tomato_mosaic_virus": {
        "name": "Virus de la mosaïque de la tomate",
        "description": "Une maladie virale qui affecte les feuilles et perturbe le développement de la plante.",
        "symptoms": [
            "Alternance de zones vert clair et vert foncé.",
            "Déformation des feuilles.",
            "Croissance irrégulière."
        ],
        "causes": "Provoquée par le Tomato mosaic virus (ToMV). Transmission possible par les semences, les outils et le contact.",
        "prevention": [
            "Utiliser des semences saines.",
            "Désinfecter les outils.",
            "Éviter les contacts entre plantes infectées et saines.",
            "Retirer les plantes contaminées."
        ]
    },

    "Tomato___healthy": {
        "name": "Plante saine",
        "description": "Aucun symptôme correspondant aux maladies connues de notre modèle n'a été détecté sur cette image.",
        "symptoms": [
            "Feuilles généralement vertes.",
            "Absence de symptômes caractéristiques.",
            "Aspect général normal."
        ],
        "causes": "Aucune maladie détectée par le modèle sur l'image analysée.",
        "prevention": [
            "Maintenir un arrosage adapté.",
            "Assurer une bonne nutrition.",
            "Inspecter régulièrement les feuilles.",
            "Maintenir de bonnes conditions de culture."
        ]
    }
}


# ==========================================
# GENERATION DU RAPPORT PDF INDIVIDUEL
# ==========================================

def generate_analysis_pdf(
    image,
    disease_data,
    confidence,
    analysis_date,
    image_name,
    analysis_status,
    overlay_image=None
):

    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "PlantCareTitle",
        parent=styles["Title"],
        fontSize=23,
        textColor=colors.HexColor("#15803d"),
        alignment=TA_CENTER,
        spaceAfter=8
    )

    subtitle_style = ParagraphStyle(
        "PlantCareSubtitle",
        parent=styles["Normal"],
        fontSize=11,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=18
    )

    heading_style = ParagraphStyle(
        "PlantCareHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#15803d"),
        fontSize=14,
        spaceBefore=12,
        spaceAfter=8
    )

    normal_style = ParagraphStyle(
        "PlantCareNormal",
        parent=styles["BodyText"],
        fontSize=10,
        leading=15,
        spaceAfter=5
    )

    story = []

    # En-tête
    story.append(
        Paragraph("PlantCare AI", title_style)
    )

    story.append(
        Paragraph(
            "Rapport individuel d'analyse d'une feuille de tomate",
            subtitle_style
        )
    )

    story.append(
        Paragraph("1. Informations générales", heading_style)
    )

    info_data = [
        ["Nom de l'image", escape(str(image_name))],
        ["Date de l'analyse", escape(str(analysis_date))],
        ["Résultat", escape(str(disease_data["name"]))],
        ["Statut", escape(str(analysis_status))],
        ["Confiance du modèle", f"{confidence:.2f} %"]
    ]

    info_table = Table(
        info_data,
        colWidths=[5 * cm, 11 * cm]
    )

    info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1),
         colors.HexColor("#dcfce7")),
        ("TEXTCOLOR", (0, 0), (-1, -1),
         colors.HexColor("#1f2937")),
        ("GRID", (0, 0), (-1, -1), 0.5,
         colors.HexColor("#d1d5db")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(info_table)

    # Image originale
    story.append(
        Paragraph("2. Image analysée", heading_style)
    )

    original_buffer = BytesIO()
    image.convert("RGB").save(
        original_buffer,
        format="JPEG",
        quality=90
    )
    original_buffer.seek(0)

    original_pdf_image = PDFImage(
        original_buffer,
        width=8 * cm,
        height=8 * cm,
        kind="proportional"
    )

    story.append(original_pdf_image)

    # Grad-CAM
    if overlay_image is not None:

        story.append(
            Paragraph(
                "3. Visualisation Grad-CAM",
                heading_style
            )
        )

        overlay_buffer = BytesIO()

        overlay_image.convert("RGB").save(
            overlay_buffer,
            format="JPEG",
            quality=90
        )

        overlay_buffer.seek(0)

        gradcam_pdf_image = PDFImage(
            overlay_buffer,
            width=8 * cm,
            height=8 * cm,
            kind="proportional"
        )

        story.append(gradcam_pdf_image)

        story.append(
            Paragraph(
                "Grad-CAM met en évidence les régions de l'image "
                "qui contribuent davantage à la prédiction du modèle.",
                normal_style
            )
        )

    # Informations sur le résultat
    story.append(
        Paragraph(
            "4. Informations phytosanitaires",
            heading_style
        )
    )

    story.append(
        Paragraph(
            "<b>Description :</b> "
            + escape(disease_data["description"]),
            normal_style
        )
    )

    story.append(
        Paragraph("<b>Symptômes :</b>", normal_style)
    )

    for symptom in disease_data["symptoms"]:
        story.append(
            Paragraph(
                "• " + escape(symptom),
                normal_style
            )
        )

    story.append(
        Paragraph(
            "<b>Causes :</b> "
            + escape(disease_data["causes"]),
            normal_style
        )
    )

    story.append(
        Paragraph(
            "<b>Conseils de prévention :</b>",
            normal_style
        )
    )

    for advice in disease_data["prevention"]:
        story.append(
            Paragraph(
                "• " + escape(advice),
                normal_style
            )
        )

    # Avertissement
    story.append(Spacer(1, 15))

    warning_style = ParagraphStyle(
        "Warning",
        parent=normal_style,
        textColor=colors.HexColor("#92400e"),
        backColor=colors.HexColor("#fef3c7"),
        borderPadding=8
    )

    warning_text = (
        "Attention : cette analyse constitue une prédiction "
        "expérimentale réalisée par un modèle d'intelligence artificielle. "
        "Elle ne remplace pas un diagnostic phytosanitaire professionnel."
    )

    if analysis_status == "Résultat incertain":
        warning_text += (
            " Le niveau de confiance est inférieur au seuil configuré. "
            "Le résultat doit être interprété avec prudence."
        )

    story.append(
        Paragraph(
            escape(warning_text),
            warning_style
        )
    )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "Document généré automatiquement par PlantCare AI.",
            subtitle_style
        )
    )

    document.build(story)

    pdf_buffer.seek(0)

    return pdf_buffer

# ==========================================
# 6. STYLE CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #101b17;
    color: #f1f5f2;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: #f0fdf4 !important;
}

p, label, .stMarkdown {
    color: #d1d5db;
}

.main-title {
    font-size: 42px;
    font-weight: bold;
    color: #4ade80;
}

.subtitle {
    color: #a7f3d0;
    font-size: 18px;
}

.info-card {
    background-color: #1e3028;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #355344;
    text-align: center;
}

.info-number {
    font-size: 30px;
    font-weight: bold;
    color: #4ade80;
}

.info-label {
    color: #d1d5db;
    font-size: 14px;
}

[data-testid="stSidebar"] {
    background-color: #17251e;
}

.stButton button {
    background-color: #15803d;
    color: white;
    border-radius: 10px;
    border: none;
}

[data-testid="stFileUploader"] {
    background-color: #1e3028;
    border-radius: 12px;
    padding: 10px;
}

[data-testid="stMetric"] {
    background-color: #1e3028;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #355344;
}

.disease-card, .history-card {
    background-color: #1e3028;
    border: 1px solid #355344;
    border-radius: 15px;
    padding: 20px;
    margin-top: 15px;
}

.disease-description {
    color: #d1d5db;
    font-size: 16px;
    line-height: 1.7;
}

.history-title {
    color: #4ade80;
    font-size: 25px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 7. MENU LATERAL
# ==========================================

st.sidebar.title("🌿 PlantCare AI")

st.sidebar.write(
    "Détection intelligente des maladies des plantes"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Tableau de bord",
        "Détection",
        "Historique",
        "À propos"
    ],
    key="navigation_page"
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Projet basé sur l'intelligence artificielle "
    "et le Deep Learning."
)

if model_loaded:
    st.sidebar.success("Modèle MobileNetV2 chargé")
else:
    st.sidebar.error("Modèle non disponible")

st.sidebar.metric(
    "Analyses effectuées",
    len(get_analyses())
)


# ==========================================
# 8. PAGE ACCUEIL
# ==========================================

if page == "Accueil":

    st.markdown(
        '<div class="main-title">🌿 PlantCare AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Une solution intelligente pour détecter '
        'les maladies des feuilles de tomate.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.subheader("Bienvenue sur PlantCare AI 👋")

    st.write("""
    Notre application utilise l'intelligence artificielle
    et le Deep Learning pour analyser les images des feuilles
    de tomate et identifier les maladies potentielles.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <div class="info-number">10</div>
            <div class="info-label">Classes étudiées</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <div class="info-number">90.97%</div>
            <div class="info-label">Précision validation</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <div class="info-number">AI</div>
            <div class="info-label">Intelligence artificielle</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("Comment fonctionne notre application ?")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 📷 Importer")
        st.write("Importer une image d'une feuille de tomate.")

    with col2:
        st.markdown("### 🧠 Analyser")
        st.write("Notre modèle MobileNetV2 analyse l'image.")

    with col3:
        st.markdown("### 📊 Résultat")
        st.write(
            "Afficher la maladie détectée, son niveau de confiance "
            "et sa visualisation Grad-CAM."
        )

# ==========================================
# PAGE TABLEAU DE BORD STATISTIQUE
# ==========================================

elif page == "Tableau de bord":

    st.title("📊 Tableau de bord statistique")

    st.write(
        "Visualisez les statistiques et les résultats "
        "des analyses effectuées avec PlantCare AI."
    )

    st.markdown("---")

    # Récupération des analyses depuis SQLite
    history = get_analyses()

    if len(history) == 0:

        st.info(
            "Aucune analyse disponible. "
            "Commencez par analyser une image pour alimenter "
            "le tableau de bord."
        )

    else:

        # Préparation des données
        df = pd.DataFrame(history)

        df["confidence"] = pd.to_numeric(
            df["confidence"],
            errors="coerce"
        )

        # ==================================
        # 1. INDICATEURS PRINCIPAUX
        # ==================================

        total_analyses = len(df)

        healthy_count = (
            df["status"] == "Plante saine"
        ).sum()

        disease_count = (
            df["status"] == "Maladie détectée"
        ).sum()

        average_confidence = df["confidence"].mean()

        st.subheader("📌 Vue d'ensemble")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Total des analyses",
                total_analyses
            )

        with col2:
            st.metric(
                "Plantes saines",
                int(healthy_count)
            )

        with col3:
            st.metric(
                "Maladies détectées",
                int(disease_count)
            )

        with col4:
            st.metric(
                "Confiance moyenne",
                f"{average_confidence:.2f}%"
                if pd.notna(average_confidence)
                else "N/A"
            )

        st.markdown("---")

        # ==================================
        # 2. REPARTITION DES RESULTATS
        # ==================================

        st.subheader("📊 Répartition des résultats")

        status_data = pd.DataFrame({
            "Statut": [
                "Plante saine",
                "Maladie détectée"
            ],
            "Nombre": [
                int(healthy_count),
                int(disease_count)
            ]
        })

        st.bar_chart(
            status_data.set_index("Statut")
        )

        st.markdown("---")

        # ==========================================
        # REPARTITION DES MALADIES DETECTEES
        # ==========================================

        st.markdown("---")
        st.subheader("🦠 Répartition des maladies détectées")

        # Récupération des analyses depuis SQLite
        history = get_analyses()

        if history:
            df_diseases = pd.DataFrame(history)

            # Garder uniquement les analyses où une maladie a été détectée
            diseases_only = df_diseases[
                df_diseases["status"] == "Maladie détectée"
            ]

            if not diseases_only.empty:

                # Compter le nombre de détections par maladie
                disease_counts = (
                    diseases_only["disease"]
                    .value_counts()
                    .reset_index()
                )

                disease_counts.columns = [
                    "Maladie",
                    "Nombre de détections"
                ]

                # Afficher le graphique
                st.bar_chart(
                    disease_counts.set_index("Maladie"),
                    y="Nombre de détections"
                )

                # Afficher également les statistiques détaillées
                st.markdown("### 📋 Détail des détections")

                st.dataframe(
                    disease_counts,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info(
                    "Aucune maladie n'a encore été détectée."
                )

        else:
            st.info(
                "Aucune analyse disponible pour le moment."
            )

        # ==========================================
        # EVOLUTION DES ANALYSES DANS LE TEMPS
        # ==========================================

        st.markdown("---")
        st.subheader("📈 Évolution des analyses dans le temps")

        # Récupération de l'historique
        history = get_analyses()

        if history:
            df_evolution = pd.DataFrame(history)

            # Conversion des dates en format datetime
            df_evolution["date"] = pd.to_datetime(
                df_evolution["date"],
                dayfirst=True,
                errors="coerce"
            )

            # Supprimer les dates invalides
            df_evolution = df_evolution.dropna(subset=["date"])

            if not df_evolution.empty:

                # Extraire uniquement le jour
                df_evolution["Jour"] = (
                    df_evolution["date"].dt.date
                )

                # Compter le nombre d'analyses par jour
                daily_counts = (
                    df_evolution.groupby("Jour")
                    .size()
                    .reset_index(name="Nombre d'analyses")
                )

                # Trier les dates dans l'ordre chronologique
                daily_counts = daily_counts.sort_values("Jour")

                # Afficher le graphique
                st.line_chart(
                    daily_counts.set_index("Jour"),
                    y="Nombre d'analyses"
                )

                # Afficher le détail
                st.markdown("### 📅 Détail des analyses par jour")

                st.dataframe(
                    daily_counts,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("Aucune date valide disponible.")

        else:
            st.info("Aucune analyse disponible pour le moment.")

        # ==========================================
        # REPARTITION DES NIVEAUX DE CONFIANCE
        # ==========================================

        st.markdown("---")
        st.subheader("🎯 Répartition des niveaux de confiance")

        # Récupération de l'historique
        history = get_analyses()

        if history:
            df_confidence = pd.DataFrame(history)

            # Conversion de la confiance en valeur numérique
            df_confidence["confidence"] = pd.to_numeric(
                df_confidence["confidence"],
                errors="coerce"
            )

            # Supprimer les valeurs invalides
            df_confidence = df_confidence.dropna(
                subset=["confidence"]
            )

            if not df_confidence.empty:

                # Vérifier si les valeurs sont enregistrées entre 0 et 1
                if df_confidence["confidence"].max() <= 1:
                    df_confidence["confidence"] *= 100

                # Définir les niveaux de confiance
                bins = [0, 60, 80, 100.0001]
                labels = [
                    "Faible (< 60 %)",
                    "Moyenne (60 à 79 %)",
                    "Élevée (80 à 100 %)"
                ]

                df_confidence["Niveau"] = pd.cut(
                    df_confidence["confidence"],
                    bins=bins,
                    labels=labels,
                    right=False,
                    include_lowest=True
                )

                # Compter les analyses par niveau
                confidence_counts = (
                    df_confidence["Niveau"]
                    .value_counts()
                    .reindex(labels, fill_value=0)
                    .reset_index()
                )

                confidence_counts.columns = [
                    "Niveau de confiance",
                    "Nombre d'analyses"
                ]

                # Afficher le graphique
                st.bar_chart(
                    confidence_counts.set_index(
                        "Niveau de confiance"
                    ),
                    y="Nombre d'analyses"
                )

                # Afficher les détails
                st.markdown("### 📋 Détail des niveaux de confiance")

                st.dataframe(
                    confidence_counts,
                    use_container_width=True,
                    hide_index=True
                )

                # Afficher la confiance moyenne
                moyenne = df_confidence["confidence"].mean()

                st.metric(
                    "Confiance moyenne",
                    f"{moyenne:.2f} %"
                )

            else:
                st.info("Aucune valeur de confiance disponible.")

        else:
            st.info("Aucune analyse disponible pour le moment.")

        st.markdown("---")

        # ==================================
        # 3. MALADIES LES PLUS DETECTEES
        # ==================================

        st.subheader("🦠 Maladies les plus détectées")

        disease_df = df[
            df["status"] == "Maladie détectée"
        ]

        if len(disease_df) > 0:

            disease_counts = (
                disease_df["disease"]
                .value_counts()
                .reset_index()
            )

            disease_counts.columns = [
                "Maladie",
                "Nombre d'analyses"
            ]

            st.bar_chart(
                disease_counts.set_index("Maladie")
            )

        else:

            st.info(
                "Aucune maladie détectée pour le moment."
            )

        st.markdown("---")

        # ==================================
        # 4. EVOLUTION DES ANALYSES
        # ==================================

        st.subheader("📅 Évolution des analyses")

        df["date_parsed"] = pd.to_datetime(
            df["date"],
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce"
        )

        date_df = df.dropna(
            subset=["date_parsed"]
        ).copy()

        if len(date_df) > 0:

            date_df["Jour"] = (
                date_df["date_parsed"].dt.date
            )

            daily_counts = (
                date_df.groupby("Jour")
                .size()
                .reset_index(name="Nombre d'analyses")
            )

            daily_counts["Jour"] = (
                pd.to_datetime(daily_counts["Jour"])
            )

            daily_counts = daily_counts.set_index("Jour")

            st.line_chart(daily_counts)

        else:

            st.info(
                "Les dates des analyses ne sont pas disponibles."
            )

        st.markdown("---")

        # ==================================
        # 5. DISTRIBUTION DE LA CONFIANCE
        # ==================================

        st.subheader("🎯 Distribution des niveaux de confiance")

        confidence_df = df.dropna(
            subset=["confidence"]
        ).copy()

        if len(confidence_df) > 0:

            confidence_df["Tranche"] = pd.cut(
                confidence_df["confidence"],
                bins=[0, 60, 80, 100.01],
                labels=[
                    "Moins de 60 %",
                    "60 à 80 %",
                    "80 à 100 %"
                ],
                right=False
            )

            confidence_counts = (
                confidence_df["Tranche"]
                .value_counts(sort=False)
                .reset_index()
            )

            confidence_counts.columns = [
                "Niveau de confiance",
                "Nombre d'analyses"
            ]

            st.bar_chart(
                confidence_counts.set_index(
                    "Niveau de confiance"
                )
            )

        else:

            st.info(
                "Aucune donnée de confiance disponible."
            )

        st.markdown("---")

        st.caption(
            "Les statistiques présentées correspondent aux analyses "
            "enregistrées dans l'application. La confiance moyenne "
            "ne représente pas la précision scientifique du modèle."
        )


# ==========================================
# 9. PAGE DETECTION
# ==========================================

elif page == "Détection":

    st.title("🔍 Détection des maladies")

    st.write(
        "Importez une image d'une feuille de tomate "
        "pour identifier une éventuelle maladie."
    )

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Choisir une image de feuille",
        type=["jpg", "jpeg", "png"],
        key="detection_uploader"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

        except Exception:
            st.error("Impossible de lire cette image.")
            st.stop()

        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Image importée")
            st.image(
                image,
                caption="Feuille de tomate",
                use_container_width=True
            )

        with col2:
            st.subheader("Analyse")
            st.write(
                "Cliquez sur le bouton ci-dessous "
                "pour lancer la détection."
            )

            analyze = st.button(
                "🧠 Analyser l'image",
                type="primary",
                use_container_width=True
            )

        if analyze:

            if not model_loaded:
                st.error("Le modèle n'est pas disponible.")

            else:

                with st.spinner("Analyse de l'image en cours..."):

                    # ==================================
                    # PREDICTION MOBILENETV2
                    # ==================================

                    image_resized = image.resize(
                        (160, 160),
                        Image.Resampling.BILINEAR
                    )

                    image_array = np.asarray(
                        image_resized,
                        dtype=np.float32
                    )

                    image_batch = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    predictions = model(
                        image_batch,
                        training=False
                    ).numpy()[0]

                    predicted_index = int(
                        np.argmax(predictions)
                    )

                    predicted_class = CLASS_NAMES[
                        predicted_index
                    ]

                    confidence = float(
                        predictions[predicted_index] * 100
                    )

                    disease_data = DISEASE_INFO[predicted_class]

                    # ==================================
                    # GENERATION GRAD-CAM
                    # ==================================

                    gradcam_heatmap = None

                    try:

                        gradcam_heatmap, gradcam_class, gradcam_confidence = (
                            generate_gradcam(
                                image_batch,
                                model,
                                predicted_index
                            )
                        )

                        # Vérification de cohérence
                        if gradcam_class != predicted_index:
                            st.warning(
                                "La classe expliquée par Grad-CAM "
                                "ne correspond pas à la prédiction principale."
                            )
                            gradcam_heatmap = None

                        else:
                            st.success(
                                "Grad-CAM généré pour la classe prédite."
                            )

                    except Exception as e:

                        st.error(
                            "Erreur pendant la génération de Grad-CAM."
                        )

                        st.error(
                            f"{type(e).__name__} : {str(e)}"
                        )

                        with st.expander(
                            "Afficher les détails techniques"
                        ):
                            st.code(traceback.format_exc())

                        gradcam_heatmap = None

                # ==================================
                # ENREGISTREMENT SQLITE
                # ==================================

                analysis_date = datetime.now().strftime(
                    "%d/%m/%Y %H:%M:%S"
                )

                if confidence < CONFIDENCE_THRESHOLD:
                    analysis_status = "Résultat incertain"
                elif predicted_class == "Tomato___healthy":
                    analysis_status = "Plante saine"
                else:
                    analysis_status = "Maladie détectée"

                add_analysis(
                    image_name=uploaded_file.name,
                    image_bytes=uploaded_file.getvalue(),
                    disease=disease_data["name"],
                    confidence=round(confidence, 2),
                    date=analysis_date,
                    status=analysis_status
                )

                st.success(
                    "✅ Analyse enregistrée dans la base de données !"
                )

                # ==================================
                # RESULTATS
                # ==================================

                st.markdown("---")
                st.subheader("📊 Résultat de l'analyse")

                if confidence < CONFIDENCE_THRESHOLD:
                    st.warning(
                        f"⚠️ Résultat incertain : la confiance du modèle "
                        f"({confidence:.2f} %) est inférieure au seuil "
                        f"de {CONFIDENCE_THRESHOLD:.0f} %."
                    )
                    st.info(
                        "La classe affichée est la prédiction la plus probable "
                        "du modèle, mais elle n'est pas suffisamment fiable. "
                        "Essayez avec une photo plus nette, bien éclairée, "
                        "centrée sur une feuille de tomate."
                    )
                    st.markdown(
                        f"### Prédiction provisoire : {disease_data['name']}"
                    )

                elif predicted_class == "Tomato___healthy":
                    st.success("🌿 Feuille saine détectée")
                    st.markdown(
                        f"### Classification : {disease_data['name']}"
                    )

                else:
                    st.warning("⚠️ Maladie potentiellement détectée")
                    st.markdown(
                        f"### Classification : {disease_data['name']}"
                    )

                st.metric(
                    "Niveau de confiance du modèle",
                    f"{confidence:.2f} %"
                )

                st.progress(
                    min(max(confidence / 100, 0.0), 1.0)
                )

                st.caption(
                    f"Seuil de confiance configuré : "
                    f"{CONFIDENCE_THRESHOLD:.0f} %"
                )

                # ==================================
                # TOP 3
                # ==================================

                st.markdown("---")
                st.subheader("🏆 Top 3 des prédictions")

                top_indices = np.argsort(predictions)[::-1][:3]

                for index in top_indices:

                    class_name = CLASS_NAMES[index]

                    probability = float(
                        predictions[index] * 100
                    )

                    display_name = DISEASE_INFO[
                        class_name
                    ]["name"]

                    st.write(f"**{display_name}**")

                    st.progress(
                        min(max(probability / 100, 0.0), 1.0)
                    )

                    st.caption(
                        f"Confiance : {probability:.2f}%"
                    )

                # ==================================
                # VISUALISATION GRAD-CAM
                # ==================================

                st.markdown("---")
                st.subheader("🔬 Visualisation Grad-CAM")

                st.write("""
                Grad-CAM permet de visualiser les régions de l'image
                qui contribuent le plus à la prédiction du modèle
                MobileNetV2.
                """)

                overlay_image = None

                if gradcam_heatmap is not None:

                    try:

                        heatmap_image, overlay_image = (
                            create_gradcam_overlay(
                                image,
                                gradcam_heatmap
                            )
                        )

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.image(
                                image,
                                caption="Image originale",
                                use_container_width=True
                            )

                        with col2:
                            st.image(
                                heatmap_image,
                                caption="Heatmap Grad-CAM",
                                use_container_width=True
                            )

                        with col3:
                            st.image(
                                overlay_image,
                                caption="Image + Grad-CAM",
                                use_container_width=True
                            )

                        st.success(
                            "✅ Visualisation Grad-CAM générée avec succès !"
                        )

                        st.info("""
                        Les zones rouges et jaunes représentent les régions
                        qui contribuent davantage à la prédiction du modèle.
                        Les zones bleues représentent une contribution plus faible.
                        """)

                    except Exception as e:

                        st.error(
                            f"Erreur lors de l'affichage Grad-CAM : {e}"
                        )

                else:

                    st.warning(
                        "La visualisation Grad-CAM n'a pas pu être générée."
                    )

                # ==================================
                # FICHE EXPLICATIVE
                # ==================================

                st.markdown("---")
                st.subheader("📚 Comprendre le résultat")

                st.markdown(
                    f"### 🌿 {disease_data['name']}"
                )

                st.markdown(
                    f"""
                    <div class="disease-card">
                        <h4>📝 Description</h4>
                        <p class="disease-description">
                            {disease_data['description']}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown("### 🔬 Symptômes visibles")

                for symptom in disease_data["symptoms"]:
                    st.markdown(f"- {symptom}")

                st.markdown(
                    "### 🦠 Causes et conditions favorables"
                )

                st.info(disease_data["causes"])

                st.markdown("### 🛡️ Conseils de prévention")

                for advice in disease_data["prevention"]:
                    st.markdown(f"- {advice}")

                st.markdown("---")

                # ==========================================
                # TELECHARGEMENT DU RAPPORT PDF
                # ==========================================

                st.markdown("---")
                st.subheader("📄 Télécharger le rapport d'analyse")

                try:

                    pdf_report = generate_analysis_pdf(
                        image=image,
                        disease_data=disease_data,
                        confidence=confidence,
                        analysis_date=analysis_date,
                        image_name=uploaded_file.name,
                        analysis_status=analysis_status,
                        overlay_image=overlay_image
                    )

                    st.download_button(
                        label="📄 Télécharger le rapport PDF",
                        data=pdf_report.getvalue(),
                        file_name="rapport_plantcare.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        on_click="ignore"
                    )

                except Exception as e:

                    st.error(
                        f"Impossible de générer le rapport PDF : {e}"
                    )

                st.caption("""
                ⚠️ Ces informations sont générales.
                La prédiction et la visualisation Grad-CAM sont des
                outils expérimentaux et ne remplacent pas un diagnostic
                phytosanitaire professionnel.
                """)


# ==========================================
# 10. PAGE HISTORIQUE
# ==========================================

elif page == "Historique":

    st.title("📚 Historique des analyses")

    st.markdown(
        '<div class="subtitle">'
        'Retrouvez et consultez toutes vos analyses précédentes.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    history = get_analyses()

    if len(history) == 0:

        st.info(
            "🌱 Aucun historique disponible pour le moment. "
            "Commencez par analyser une image de feuille de tomate."
        )

        if st.button("🔍 Aller à la détection"):
            st.session_state.navigation_page = "Détection"
            st.rerun()

    else:

        # STATISTIQUES

        total_analyses = len(history)

        healthy_count = sum(
            1 for item in history
            if item["status"] == "Plante saine"
        )

        uncertain_count = sum(
            1 for item in history
            if item["status"] == "Résultat incertain"
        )

        disease_count = sum(
            1 for item in history
            if item["status"] == "Maladie détectée"
        )

        average_confidence = sum(
            item["confidence"] for item in history
        ) / total_analyses

        st.subheader("📊 Vue d'ensemble")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total des analyses", total_analyses)

        with col2:
            st.metric("Plantes saines", healthy_count)

        with col3:
            st.metric("Maladies détectées", disease_count)

        with col4:
            st.metric("Résultats incertains", uncertain_count)

        st.metric(
            "Confiance moyenne",
            f"{average_confidence:.2f} %"
        )

        st.markdown("---")

        # TABLEAU HISTORIQUE

        st.subheader("📋 Tableau des analyses")

        table_data = []

        for item in history:
            table_data.append({
                "Image": item["image_name"],
                "Résultat": item["disease"],
                "Confiance": f"{item['confidence']:.2f}%",
                "Date": item["date"],
                "Statut": item["status"]
            })

        df = pd.DataFrame(table_data)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")

        # DETAILS DES ANALYSES

        st.subheader("🖼️ Détails des analyses")

        for item in history:

            with st.expander(
                f"{item['disease']} — {item['date']}"
            ):

                col1, col2 = st.columns([1, 2])

                with col1:

                    try:
                        history_image = Image.open(
                            BytesIO(item["image_bytes"])
                        )

                        st.image(
                            history_image,
                            caption=item["image_name"],
                            use_container_width=True
                        )

                    except Exception:
                        st.warning("Image indisponible.")

                with col2:

                    st.markdown(
                        f"**Résultat :** {item['disease']}"
                    )

                    st.markdown(
                        f"**Confiance :** {item['confidence']:.2f}%"
                    )

                    st.markdown(
                        f"**Date :** {item['date']}"
                    )

                    if item["status"] == "Plante saine":
                        st.success("🌿 Plante saine")
                    elif item["status"] == "Résultat incertain":
                        st.warning(
                            "⚠️ Résultat incertain : confiance inférieure "
                            f"à {CONFIDENCE_THRESHOLD:.0f} %"
                        )
                    else:
                        st.warning("⚠️ Maladie détectée")

        # SUPPRESSION HISTORIQUE

        st.markdown("---")
        st.subheader("🗑️ Gestion de l'historique")

        st.warning(
            "Attention : cette action supprimera définitivement "
            "toutes les analyses enregistrées dans SQLite."
        )

        if st.button(
            "🗑️ Supprimer tout l'historique",
            type="secondary",
            use_container_width=True
        ):

            clear_analyses()

            st.success(
                "Historique supprimé définitivement."
            )

            st.rerun()


# ==========================================
# 11. PAGE A PROPOS
# ==========================================

elif page == "À propos":

    st.title("🌱 À propos de PlantCare AI")

    st.write("""
    PlantCare AI est un projet académique basé sur
    l'intelligence artificielle et le Deep Learning.

    Le projet utilise MobileNetV2, un réseau de neurones
    convolutif pré-entraîné, pour classifier les images
    des feuilles de tomate.
    """)

    st.markdown("---")

    st.subheader("Technologies utilisées")

    technologies = [
        "Python",
        "TensorFlow / Keras",
        "MobileNetV2",
        "Grad-CAM",
        "Streamlit",
        "NumPy",
        "Pandas",
        "Matplotlib",
        "Pillow",
        "SQLite"
    ]

    for technology in technologies:
        st.write(f"✅ {technology}")

    st.markdown("---")

    st.subheader("Objectif du projet")

    st.write("""
    Faciliter l'identification des maladies des feuilles
    de tomate grâce à une analyse automatique des images.

    Grad-CAM permet également de visualiser les régions
    de l'image qui influencent les prédictions du modèle.
    """)

    st.subheader("Notre modèle")

    st.write("""
    MobileNetV2 a été entraîné sur 10 classes.

    Précision de validation obtenue : 90,97 %.

    Le modèle analyse les images redimensionnées
    en 160 × 160 pixels.
    """)

    st.info(
        "Les résultats sont des prédictions expérimentales "
        "et ne remplacent pas un diagnostic phytosanitaire."
    )