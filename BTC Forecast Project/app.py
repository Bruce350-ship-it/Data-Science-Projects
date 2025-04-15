from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
import joblib
import numpy as np

model = load_model('btc_forecast_model.keras')
scaler = joblib.load('btc_scaler.pkl')

features = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        print("✅ Received request")
        input_data = request.get_json(force=True)['input']
        print("✅ Parsed input")

        input_array = np.array(input_data)

        if input_array.shape != (30, 6):
            print("❌ Invalid shape:", input_array.shape)
            return jsonify({'error': 'Input must be shape [30, 6]'})

        print("✅ Input shape is valid")

        scaled_input = scaler.transform(input_array)
        model_input = scaled_input.reshape(1, 30, 6)

        print("✅ Scaled and reshaped input")

        prediction = model.predict(model_input)
        
        dummy = np.zeros((1, len(features)))
        dummy[0, features.index('Close')] = prediction[0][0]
        
        real_price = scaler.inverse_transform(dummy)[0, features.index('Close')]
        
        print("✅ Prediction complete:", prediction)
        
        return jsonify({
            'predicted_close_scaled': float(prediction[0][0]),
            'predicted_close_usd': float(real_price)
        })

    except Exception as e:
        print("❌ Exception:", e)
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)