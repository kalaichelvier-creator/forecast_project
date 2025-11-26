# Advanced Time Series Forecasting (simplified, single-file)
# LSTM + Attention on a synthetic multivariate dataset
# Run with: python project.py

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Layer, Multiply, Permute, RepeatVector, Activation
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import math
import random
import os

# reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)

# ---------------------------
# 1) Synthetic multivariate data
# ---------------------------
def generate_multivariate_time_series(n_steps=5000, n_features=6, noise_level=0.05):
    t = np.arange(n_steps)
    data = np.zeros((n_steps, n_features), dtype=np.float32)

    # feature 0: seasonal sine
    data[:, 0] = np.sin(0.02 * t)  

    # feature 1: seasonal cosine with other frequency
    data[:, 1] = np.cos(0.03 * t + 0.5)

    # feature 2: trend
    data[:, 2] = 0.0004 * t

    # feature 3: combination (useful predictor)
    data[:, 3] = 0.6 * np.sin(0.02 * t) + 0.4 * np.cos(0.01 * t + 0.2)

    # feature 4: random walk-like noise
    rw = np.cumsum(np.random.normal(0, noise_level, n_steps))
    data[:, 4] = rw / np.max(np.abs(rw) + 1e-9)

    # feature 5: occasional spikes (anomalies)
    spikes = np.zeros(n_steps)
    for i in range(50, n_steps, 200):
        spikes[i:i+3] = np.random.uniform(0.5, 1.0)
    data[:, 5] = spikes

    # normalize each feature roughly to [-1,1] band (scaler will adjust later)
    data = data.astype(np.float32)
    return data

# ---------------------------
# 2) Prepare sequences
# ---------------------------
def create_sequences(data, seq_len=30, target_feature=0):
    X = []
    y = []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len, target_feature])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# ---------------------------
# 3) Attention Layer (simple attention over time steps)
# ---------------------------
class AttentionLayer(Layer):
    def _init_(self, **kwargs):
        super(AttentionLayer, self)._init_(**kwargs)

    def build(self, input_shape):
        # input_shape: (batch, timesteps, features)
        self.W = self.add_weight(name='attn_w', shape=(input_shape[-1],), initializer='random_normal', trainable=True)
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs, mask=None):
        # inputs: (batch, timesteps, features)
        # score: dot product between inputs and W -> (batch, timesteps)
        scores = tf.tensordot(inputs, self.W, axes=1)  # (batch, timesteps)
        weights = tf.nn.softmax(scores, axis=1)        # (batch, timesteps)
        weights_expanded = tf.expand_dims(weights, axis=-1)  # (batch, timesteps, 1)
        context = tf.reduce_sum(inputs * weights_expanded, axis=1)  # (batch, features)
        return context  # returns context vector

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2])

# ---------------------------
# 4) Build models
# ---------------------------
def build_baseline_lstm(seq_len, n_features, latent_dim=64):
    inp = Input(shape=(seq_len, n_features))
    x = LSTM(latent_dim, return_sequences=False)(inp)
    out = Dense(1, activation='linear')(x)
    model = Model(inputs=inp, outputs=out, name='baseline_lstm')
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model

def build_attention_lstm(seq_len, n_features, latent_dim=64):
    inp = Input(shape=(seq_len, n_features))
    x = LSTM(latent_dim, return_sequences=True)(inp)  # keep sequences for attention
    attn = AttentionLayer()(x)                         # (batch, latent_dim)
    out = Dense(1, activation='linear')(attn)
    model = Model(inputs=inp, outputs=out, name='attention_lstm')
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model

# ---------------------------
# 5) Main run: data, training, evaluation
# ---------------------------
def main():
    # parameters
    N_STEPS = 5000
    SEQ_LEN = 30
    FEATURES = 6
    TEST_SIZE = 0.2
    EPOCHS = 8
    BATCH_SIZE = 64
    TARGET_FEATURE = 0

    # generate data
    raw = generate_multivariate_time_series(n_steps=N_STEPS, n_features=FEATURES, noise_level=0.05)

    # scale data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(raw)

    # create sequences
    X, y = create_sequences(scaled, seq_len=SEQ_LEN, target_feature=TARGET_FEATURE)

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, shuffle=False)

    # build models
    baseline = build_baseline_lstm(SEQ_LEN, FEATURES, latent_dim=64)
    attn_model = build_attention_lstm(SEQ_LEN, FEATURES, latent_dim=64)

    # train baseline (short epochs to keep runtime reasonable)
    baseline.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

    # evaluate baseline
    pred_base = baseline.predict(X_test, batch_size=BATCH_SIZE)
    rmse_base = math.sqrt(mean_squared_error(y_test, pred_base))
    mae_base = mean_absolute_error(y_test, pred_base)

    # train attention model
    attn_model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=1)

    # evaluate attention model
    pred_attn = attn_model.predict(X_test, batch_size=BATCH_SIZE)
    rmse_attn = math.sqrt(mean_squared_error(y_test, pred_attn))
    mae_attn = mean_absolute_error(y_test, pred_attn)

    # print results
    print("\n=== RESULTS ===")
    print(f"Baseline LSTM  - RMSE: {rmse_base:.6f}, MAE: {mae_base:.6f}")
    print(f"Attention LSTM - RMSE: {rmse_attn:.6f}, MAE: {mae_attn:.6f}")

    # example: show some predictions vs true values
    for i in range(5):
        print(f"idx {i}: true={y_test[i]:.6f}, base_pred={pred_base[i,0]:.6f}, attn_pred={pred_attn[i,0]:.6f}")

    # optionally extract attention weights for one example (useful for report)
    # We'll implement a small helper model that outputs attention scores by reusing internal layer names
    # Note: This requires we reconstruct the attention scoring (same as in AttentionLayer implementation)
    sample_input = X_test[:1]  # single example

    # compute scores manually using the trained AttentionLayer weights
    # retrieve LSTM output for the sample
    lstm_layer = attn_model.get_layer(index=1)  # LSTM is second layer in this model (Input->LSTM->Attention->Dense)
    # create sub-model to get sequence outputs
    sub_model = Model(inputs=attn_model.input, outputs=lstm_layer.output)
    seq_out = sub_model.predict(sample_input)  # shape (1, seq_len, latent_dim)
    # access attention weights vector W
    attn_layer = [l for l in attn_model.layers if isinstance(l, AttentionLayer)][0]
    W = attn_layer.get_weights()[0]  # shape (latent_dim,)
    # compute scores and softmax
    scores = np.tensordot(seq_out, W, axes=([2], [0])).squeeze()  # (seq_len,)
    weights = np.exp(scores - np.max(scores))
    weights = weights / np.sum(weights + 1e-9)
    print("\nSample attention weights (first example):")
    print(np.round(weights, 4))

if _name_ == "_main_":
    main()
