
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.preprocessing import load_spec, preprocess_window


MODEL_PATH = "/app/models/best_model.keras"
OUTPUT_PATH = Path("/app/models/model_int8.tflite")
TRAIN_PATH = "/app/data/train_FD001.txt"


def representative_dataset():
    data = np.loadtxt(TRAIN_PATH)
    spec = load_spec()

    # Select calibration windows from training engines only.
    rng = np.random.default_rng(42)
    windows = []

    for engine_id in np.unique(data[:, 0]).astype(int):
        rows = data[data[:, 0] == engine_id]
        rows = rows[np.argsort(rows[:, 1])]

        if len(rows) < 30:
            continue

        starts = np.arange(len(rows) - 29)
        chosen = rng.choice(
            starts,
            size=min(3, len(starts)),
            replace=False
        )

        for start in chosen:
            raw = rows[start:start + 30, 1:]
            processed = preprocess_window(raw, spec)
            windows.append(processed)

    rng.shuffle(windows)
    print(f"Calibration windows: {len(windows)}")

    for window in windows:
        yield [window[np.newaxis, ...].astype(np.float32)]


def main():
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    print("Loaded model:", MODEL_PATH)

    original_model = model
    model = tf.keras.models.clone_model(
        original_model,
        clone_function=lambda layer: (
            tf.keras.layers.LSTM.from_config(
                dict(layer.get_config(), unroll=True)
            )
            if isinstance(layer, tf.keras.layers.LSTM)
            else layer.__class__.from_config(layer.get_config())
        )
    )
    model.set_weights(original_model.get_weights())

    # Verify the clone before attempting conversion.
    sample = np.zeros((1, 30, 17), dtype=np.float32)
    original_pred = original_model(sample, training=False).numpy()
    cloned_pred = model(sample, training=False).numpy()

    difference = np.max(np.abs(original_pred - cloned_pred))
    print("Maximum prediction difference:", difference)

    if not np.allclose(original_pred, cloned_pred, atol=1e-4):
        raise RuntimeError("Cloned model predictions do not match")

    print("Unrolled LSTM clone verified")

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=(1, 30, 17), dtype=tf.float32)
        ]
    )
    def serving_fn(x):
        return model(x, training=False)

    concrete_fn = serving_fn.get_concrete_function()

    # Freeze trained weights into constants.
    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2
    )
    frozen_fn = convert_variables_to_constants_v2(concrete_fn)

    print("Frozen model variables into constants")

    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [frozen_fn]
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset

    # Require full integer quantization.
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    print("Starting INT8 conversion...")
    tflite_model = converter.convert()

    OUTPUT_PATH.write_bytes(tflite_model)
    print("Saved:", OUTPUT_PATH)
    print("Model size:", len(tflite_model), "bytes")

    interpreter = tf.lite.Interpreter(
        model_path=str(OUTPUT_PATH)
    )
    interpreter.allocate_tensors()

    print("Input:", interpreter.get_input_details())
    print("Output:", interpreter.get_output_details())


if __name__ == "__main__":
    main()
