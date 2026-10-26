"""Baseline 1D CNN, its ablation variants (proposal O2) and the MLP comparison model (O4)."""
import keras
from keras import layers, regularizers

N_CLASSES = 4
SIGNAL_LEN = 600

# Homework baseline; each experiment overrides only the setting it studies.
DEFAULT = dict(
    model="cnn",
    n_conv=2,               # number of Conv1D layers (depth experiment)
    filters=(32, 64),       # filters per conv layer; the last value is repeated if n_conv is larger
    kernel=5,
    pool="max",             # "max" (MaxPool + Flatten), "flatten" (no pooling) or "gap"
    pool_size=2,
    dense=64,
    dropout=0.0,
    l2=0.0,
    lr=1e-3,
    batch=16,
    epochs=50,
    aug_copies=0,
    early_stopping=False,   # the homework trained a fixed number of epochs
    patience=10,
)


def _compile(model, cfg):
    model.compile(optimizer=keras.optimizers.Adam(cfg["lr"]),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def build_cnn(cfg):
    """Conv1D(ReLU) x n_conv -> pooling -> [Dropout] -> Dense(ReLU) -> Softmax(4)."""
    reg = regularizers.l2(cfg["l2"]) if cfg["l2"] > 0 else None
    filters = list(cfg["filters"])
    filters += [filters[-1]] * (cfg["n_conv"] - len(filters))
    net = [layers.Input(shape=(SIGNAL_LEN, 1))]
    for f in filters[:cfg["n_conv"]]:
        net.append(layers.Conv1D(f, cfg["kernel"], activation="relu", kernel_regularizer=reg))
    if cfg["pool"] == "gap":
        net.append(layers.GlobalAveragePooling1D())
    else:
        if cfg["pool"] == "max":
            net.append(layers.MaxPooling1D(cfg["pool_size"]))
        net.append(layers.Flatten())
    if cfg["dropout"] > 0:
        net.append(layers.Dropout(cfg["dropout"]))
    net += [layers.Dense(cfg["dense"], activation="relu", kernel_regularizer=reg),
            layers.Dense(N_CLASSES, activation="softmax")]
    return _compile(keras.Sequential(net), cfg)


def build_mlp(cfg):
    """Fully connected comparison model on the flattened signal."""
    reg = regularizers.l2(cfg["l2"]) if cfg["l2"] > 0 else None
    net = [layers.Input(shape=(SIGNAL_LEN, 1)), layers.Flatten()]
    for units in cfg.get("hidden", (128, 64)):
        net.append(layers.Dense(units, activation="relu", kernel_regularizer=reg))
        if cfg["dropout"] > 0:
            net.append(layers.Dropout(cfg["dropout"]))
    net.append(layers.Dense(N_CLASSES, activation="softmax"))
    return _compile(keras.Sequential(net), cfg)


def build_model(cfg):
    return {"cnn": build_cnn, "mlp": build_mlp}[cfg["model"]](cfg)
