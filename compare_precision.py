import numpy as np
import tensorflow as tf

from src.edge_client import load_engines
from src.preprocessing import load_spec, preprocess_window

model = tf.keras.models.load_model(
    "/app/models/best_model.keras", compile=False
)

interpreter = tf.lite.Interpreter(
    model_path="/app/models/model_int8.tflite",
    experimental_delegates=[]
)
interpreter.allocate_tensors()

input_info = interpreter.get_input_details()[0]
output_info = interpreter.get_output_details()[0]

input_scale, input_zero = input_info["quantization"]
output_scale, output_zero = output_info["quantization"]

assert input_info["dtype"] == np.int8
assert output_info["dtype"] == np.int8
assert input_scale > 0 and output_scale > 0

spec = load_spec()
records = []

for engine_id, raw_window, true_rul in load_engines(None):
    window = preprocess_window(raw_window, spec)
    x = window[np.newaxis, ...].astype(np.float32)

    fp32_pred = float(model(x, training=False).numpy().reshape(-1)[0])

    quantized = np.clip(
        np.round(x / input_scale + input_zero),
        -128, 127
    ).astype(np.int8)

    interpreter.set_tensor(input_info["index"], quantized)
    interpreter.invoke()

    raw_output = interpreter.get_tensor(output_info["index"])
    int8_pred = float(
        (int(raw_output.reshape(-1)[0]) - output_zero)
        * output_scale
    )

    records.append((engine_id, true_rul, fp32_pred, int8_pred))

results = np.asarray(records, dtype=np.float64)

true = results[:, 1]
fp32 = results[:, 2]
int8 = results[:, 3]

def metrics(pred):
    errors = pred - true
    return np.mean(np.abs(errors)), np.sqrt(np.mean(errors ** 2))

fp_mae, fp_rmse = metrics(fp32)
int_mae, int_rmse = metrics(int8)

differences = np.abs(fp32 - int8)

print("\n===== FP32 vs INT8 RESULTS =====")
print("Engines tested:", len(results))
print(f"FP32 MAE:  {fp_mae:.4f}")
print(f"FP32 RMSE: {fp_rmse:.4f}")
print(f"INT8 MAE:  {int_mae:.4f}")
print(f"INT8 RMSE: {int_rmse:.4f}")
print(f"Mean prediction difference: {differences.mean():.4f}")
print(f"Maximum prediction difference: {differences.max():.4f}")

print("\nFirst 5 engines:")
for engine, actual, fp, quant in results[:5]:
    print(
        f"Engine {int(engine)}: true={actual:.1f}, "
        f"FP32={fp:.2f}, INT8={quant:.2f}"
    )
