
import tensorflow as tf
import numpy as np


def generate_gradcam(image_array, model, class_index):

    # 1. Récupérer MobileNetV2 depuis le modèle principal
    base_model = model.get_layer("mobilenetv2_1.00_160")

    # 2. Récupérer la dernière couche convolutionnelle
    last_conv_layer = base_model.get_layer("Conv_1")

    # 3. Créer le modèle intermédiaire
    feature_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            last_conv_layer.output,
            base_model.output
        ]
    )

    # 4. Récupérer les couches du classificateur
    pooling_layer = model.get_layer(
        "global_average_pooling2d"
    )

    dropout_layer = model.get_layer("dropout")
    dense_layer = model.get_layer("dense")

    # 5. Préparer l'image
    image = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    if len(image.shape) == 3:
        image = tf.expand_dims(image, axis=0)

    # 6. Calculer les gradients
    with tf.GradientTape() as tape:

        # Même prétraitement que le modèle principal
        rescaled_image = model.get_layer("rescaling")(image)

        conv_outputs, base_outputs = feature_model(
            rescaled_image,
            training=False
        )

        # Reproduire le classificateur
        x = pooling_layer(base_outputs)
        x = dropout_layer(x, training=False)

        # Calculer les logits
        logits = tf.linalg.matmul(
            x,
            dense_layer.kernel
        ) + dense_layer.bias

        # Utiliser la classe prédite par l'application
        class_score = logits[:, class_index]

    # 7. Calculer les gradients
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    if gradients is None:
        raise ValueError(
            "Impossible de calculer les gradients Grad-CAM."
        )

    # 8. Calculer les poids
    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
        keepdims=True
    )

    # 9. Générer la carte d'activation
    cam = tf.reduce_sum(
        weights * conv_outputs,
        axis=-1
    )

    # 10. Garder les valeurs positives
    cam = tf.nn.relu(cam)

    # 11. Normaliser la heatmap
    heatmap = cam[0]

    max_value = tf.reduce_max(heatmap)

    heatmap = tf.where(
        max_value > 0,
        heatmap / tf.maximum(max_value, 1e-10),
        tf.zeros_like(heatmap)
    )

    # 12. Récupérer la confiance du modèle principal
    predictions = model(image, training=False)

    confidence = float(
        predictions[0, class_index].numpy()
    )

    return (
        heatmap.numpy(),
        int(class_index),
        confidence
    )
