import os
import skops.io as sio


def model_fn(model_dir):
    model_path = os.path.join(model_dir, "wine_model.skops")
    scaler_path = os.path.join(model_dir, "wine_scaler.skops")
    model_types = sio.get_untrusted_types(file=model_path)
    scaler_types = sio.get_untrusted_types(file=scaler_path)
    model = sio.load(model_path, trusted=model_types)
    scaler = sio.load(scaler_path, trusted=scaler_types)
    return (model, scaler)


def predict_fn(input_data, model_and_scaler):
    model, scaler = model_and_scaler
    scaled_data = scaler.transform(input_data)
    return model.predict(scaled_data)
