# -*- coding: utf-8 -*-
"""
ANN / MLP GUI for cumulative strain prediction
Delbaz Samadian, LJMU

Compatible with the latest ANN training workflow:
- User enters raw N_cycles
- GUI converts N_cycles -> log10_N_cycles before prediction
- GUI scales inputs using ann_x_scaler.joblib
- ANN predicts scaled y_log10
- GUI inverse-scales y_log10 using ann_y_scaler.joblib
- GUI converts y_log10 back to Cumulative_strain

Required files in the same folder:
    ANN_GUI.py
    ann_model.pth
    ann_x_scaler.joblib
    ann_y_scaler.joblib
    ann_feature_cols.json

Optional files:
    ANN_Observed_vs_Predicted_95PB.png
    LJMU Logo.png
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

import torch
import torch.nn as nn


# =========================
# FILES
# =========================
MODEL_PATH = "ann_model.pth"
X_SCALER_PATH = "ann_x_scaler.joblib"
Y_SCALER_PATH = "ann_y_scaler.joblib"
FEATURE_COLS_PATH = "ann_feature_cols.json"

ANN_FIGURE_PATH = "ANN_Observed_vs_Predicted_95PB.png"
LOGO_PATH = "LJMU Logo.png"

EPS = 1e-6


# =========================
# DEVICE
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# ANN model class: must match training code
# =========================
class TabularMLP(nn.Module):
    def __init__(self, in_features: int, width: int, depth: int, dropout: float, activation: str = "relu"):
        super().__init__()

        if activation == "relu":
            act_cls = nn.ReLU
        elif activation == "gelu":
            act_cls = nn.GELU
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        layers = [nn.Linear(in_features, width), act_cls()]

        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), act_cls()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# =========================
# THEME / COLORS
# =========================
THEME = {
    "app_bg": "white",
    "header_bg": "white",
    "main_bg": "white",
    "left_bg": "white",
    "right_bg": "white",
    "title_fg": "#111111",
    "subtitle_fg": "#333333",
    "desc_fg": "#444444",
    "section_fg": "#111111",
    "label_fg": "#333333",
    "figure_title_fg": "#111111",
    "title_bg": "white",
    "input_bg": "#efefef",
    "input_fg": "#111111",
    "input_block_bg": "#00FFFF",
    "predict_btn_bg": "#BBF90F",
    "predict_btn_fg": "black",
    "result_bg": "#dff3ea",
    "result_fg": "#1d7a3b",
    "canvas_bg": "white",
    "error_fg": "red",
}

LOGO_MAX_W = 240
LOGO_MAX_H = 240


# =========================
# User-facing input names
# Model uses log10_N_cycles, but user enters N_cycles.
# =========================
DISPLAY_TO_MODEL = {
    "Confining_pressure (kPa)": "Confining_pressure (kPa)",
    "CSR": "CSR",
    "N_cycles": "log10_N_cycles",
    "Natural_density (kg/m3)": "Natural_density (kg/m3)",
    "Water_content (%)": "Water_content (%)",
    "Liquid_limit (%)": "Liquid_limit (%)",
    "Plastic_limit (%)": "Plastic_limit (%)",
    "Plasticity_index": "Plasticity_index",
}

RANGES = {
    "Confining_pressure (kPa)": "Range: 40–300",
    "CSR": "Range: 0.09–40",
    "N_cycles": "Range: 1–50000; converted internally to log10(N_cycles)",
    "Natural_density (kg/m3)": "Range: 1510–2010",
    "Water_content (%)": "Range: 15.28–57.5",
    "Liquid_limit (%)": "Range: 21.72–64",
    "Plastic_limit (%)": "Range: 13.21–28",
    "Plasticity_index": "Range: 8.51–36",
}


# =========================
# Load artifacts
# =========================
for path in [MODEL_PATH, X_SCALER_PATH, Y_SCALER_PATH, FEATURE_COLS_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required file: {path}")

with open(FEATURE_COLS_PATH, "r", encoding="utf-8") as f:
    feature_cols = json.load(f)

required_model_features = set(DISPLAY_TO_MODEL.values())
missing_from_json = [c for c in required_model_features if c not in feature_cols]
if missing_from_json:
    raise ValueError(
        "ann_feature_cols.json does not match the ANN training features.\n"
        f"Missing from ann_feature_cols.json: {missing_from_json}\n"
        f"Loaded feature_cols: {feature_cols}"
    )

x_scaler = joblib.load(X_SCALER_PATH)
y_scaler = joblib.load(Y_SCALER_PATH)

checkpoint = torch.load(MODEL_PATH, map_location=device)

if "best_params" not in checkpoint:
    raise ValueError("ann_model.pth does not contain 'best_params'. Please save the model using the latest ANN training code.")

best_params = checkpoint["best_params"]
input_dim = int(checkpoint.get("input_dim", len(feature_cols)))

model = TabularMLP(
    in_features=input_dim,
    width=int(best_params["width"]),
    depth=int(best_params["depth"]),
    dropout=float(best_params["dropout"]),
    activation=str(best_params["activation"])
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# =========================
# Prediction helpers
# =========================
def inv_target_log10(y_log10_pred, eps=EPS):
    """Inverse of y_log10 = log10(Cumulative_strain + eps)."""
    y = (10 ** y_log10_pred) - eps
    return float(np.clip(y, a_min=0, a_max=None))


def predict_output():
    try:
        raw_inputs = {}

        for display_name, widget in input_widgets.items():
            val = pd.to_numeric(widget.get(), errors="coerce")
            raw_inputs[display_name] = val

        bad = [k for k, v in raw_inputs.items() if pd.isna(v)]
        if bad:
            raise ValueError(f"Non-numeric or missing inputs in: {bad}")

        if raw_inputs["N_cycles"] <= 0:
            raise ValueError("N_cycles must be greater than 0 because log10(N_cycles) is used.")

        model_input = {}

        for display_name, model_name in DISPLAY_TO_MODEL.items():
            if display_name == "N_cycles":
                model_input[model_name] = np.log10(raw_inputs[display_name])
            else:
                model_input[model_name] = raw_inputs[display_name]

        user_df = pd.DataFrame([[model_input[c] for c in feature_cols]], columns=feature_cols)

        # ANN training used StandardScaler on X
        X_scaled = x_scaler.transform(user_df.values).astype(np.float32)
        X_tensor = torch.from_numpy(X_scaled).to(device)

        with torch.no_grad():
            pred_scaled_y = model(X_tensor).detach().cpu().numpy()

        # ANN training used StandardScaler on y_log10
        pred_log10 = float(y_scaler.inverse_transform(pred_scaled_y)[0, 0])

        pred_strain = inv_target_log10(pred_log10, eps=EPS)

        pred_value_label.config(
            text=(
                f"Predicted Cumulative_strain: {pred_strain:.6f}\n"
                f"Predicted y_log10: {pred_log10:.6f}"
            )
        )

    except Exception as e:
        messagebox.showerror("Prediction Error", str(e))


# =========================
# Tkinter App
# =========================
app = tk.Tk()
app.title("ANN Predictor")
app.geometry("1500x900")
app.configure(bg=THEME["app_bg"])

app.grid_rowconfigure(1, weight=1)
app.grid_columnconfigure(0, weight=1)


# =========================
# Header
# =========================
header = tk.Frame(app, bg=THEME["header_bg"])
header.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 6))
header.grid_columnconfigure(0, weight=1)
header.grid_columnconfigure(1, weight=0)

title = tk.Label(
    header,
    text="Prediction of Dynamic Properties of Fine-Grained Offshore Marine Sediments",
    font=("Times New Roman", 24, "bold"),
    bg=THEME["title_bg"],
    fg=THEME["title_fg"]
)
title.grid(row=0, column=0, sticky="w")

logo_label = tk.Label(header, bg=THEME["header_bg"])
logo_label.grid(row=0, column=1, rowspan=4, sticky="e", padx=(20, 0))

if os.path.exists(LOGO_PATH):
    logo_img = Image.open(LOGO_PATH)
    logo_img.thumbnail((LOGO_MAX_W, LOGO_MAX_H), Image.LANCZOS)
    logo_photo = ImageTk.PhotoImage(logo_img)
    logo_label.configure(image=logo_photo)
    logo_label.image = logo_photo
else:
    logo_label.configure(text="(Logo missing)", fg=THEME["error_fg"], font=("Times New Roman", 12))

subtitle = tk.Label(
    header,
    text="Developed by Liverpool John Moores University (LJMU), School of Engineering and Built Environment",
    font=("Times New Roman", 15, "bold"),
    bg=THEME["header_bg"],
    fg=THEME["subtitle_fg"]
)
subtitle.grid(row=1, column=0, sticky="w", pady=(6, 0))

developers = tk.Label(
    header,
    text="Developers: Delbaz Samadian; Maria Ferentinou, Michaela Gkantou, Georgios Nikitas",
    font=("Times New Roman", 13, "bold"),
    bg=THEME["header_bg"],
    fg=THEME["subtitle_fg"]
)
developers.grid(row=2, column=0, sticky="w", pady=(2, 0))

desc = tk.Label(
    header,
    text="This app predicts cumulative strain using a trained Artificial Neural Network model.",
    font=("Times New Roman", 12),
    bg=THEME["header_bg"],
    fg=THEME["desc_fg"]
)
desc.grid(row=3, column=0, sticky="w", pady=(6, 0))

sep = ttk.Separator(app, orient="horizontal")
sep.grid(row=0, column=0, sticky="ew", padx=18, pady=(220, 0))


# =========================
# Main area
# =========================
main = tk.Frame(app, bg=THEME["main_bg"])
main.grid(row=1, column=0, sticky="nsew", padx=18, pady=12)
main.grid_columnconfigure(0, weight=1)
main.grid_columnconfigure(1, weight=2)
main.grid_rowconfigure(0, weight=1)


# ---------- Left panel ----------
left = tk.Frame(main, bg=THEME["left_bg"])
left.grid(row=0, column=0, sticky="nsew", padx=(0, 15))
left.grid_columnconfigure(0, weight=1)

section_title = tk.Label(
    left,
    text="Enter raw input values",
    font=("Times New Roman", 18, "bold"),
    bg=THEME["left_bg"],
    fg=THEME["section_fg"]
)
section_title.grid(row=0, column=0, sticky="w", pady=(0, 10))

inputs_grid = tk.Frame(left, bg=THEME["left_bg"])
inputs_grid.grid(row=1, column=0, sticky="nw")
inputs_grid.grid_columnconfigure(0, weight=1)
inputs_grid.grid_columnconfigure(1, weight=1)

display_features = list(DISPLAY_TO_MODEL.keys())
half = (len(display_features) + 1) // 2
left_feats = display_features[:half]
right_feats = display_features[half:]

input_widgets = {}

def make_feature_block(parent, feat, r, c):
    block = tk.Frame(parent, bg=THEME["input_block_bg"])
    block.grid(row=r, column=c, sticky="ew", padx=14, pady=10)

    range_txt = RANGES.get(feat, "")
    text = f"{feat}   -   {range_txt}" if range_txt else feat

    lbl = tk.Label(
        block,
        text=text,
        font=("Times New Roman", 12),
        bg=THEME["input_block_bg"],
        fg=THEME["label_fg"],
        wraplength=330,
        justify="left"
    )
    lbl.pack(anchor="w")

    sb = tk.Spinbox(
        block,
        from_=-1e12,
        to=1e12,
        increment=0.1,
        width=30,
        justify="left",
        font=("Times New Roman", 12),
        bg=THEME["input_bg"],
        fg=THEME["input_fg"],
        insertbackground=THEME["input_fg"],
        relief="flat"
    )
    sb.pack(fill="x", pady=(4, 0))

    input_widgets[feat] = sb

for i, feat in enumerate(left_feats):
    make_feature_block(inputs_grid, feat, i, 0)

for i, feat in enumerate(right_feats):
    make_feature_block(inputs_grid, feat, i, 1)


# Prediction section
pred_section = tk.Frame(left, bg=THEME["left_bg"])
pred_section.grid(row=2, column=0, sticky="ew", pady=(18, 0))
pred_section.grid_columnconfigure(0, weight=1)

pred_title = tk.Label(
    pred_section,
    text="Cumulative strain prediction using the trained ANN model",
    font=("Times New Roman", 16, "bold"),
    bg=THEME["left_bg"],
    fg=THEME["section_fg"]
)
pred_title.grid(row=0, column=0, sticky="w", pady=(0, 10))

predict_btn = tk.Button(
    pred_section,
    text="Predict",
    command=predict_output,
    font=("Times New Roman", 13, "bold"),
    bg=THEME["predict_btn_bg"],
    fg=THEME["predict_btn_fg"],
    relief="flat",
    padx=16,
    pady=6
)
predict_btn.grid(row=1, column=0, sticky="w")

pred_box = tk.Frame(pred_section, bg=THEME["result_bg"], bd=0)
pred_box.grid(row=2, column=0, sticky="ew", pady=(14, 0))
pred_box.grid_columnconfigure(0, weight=1)

pred_value_label = tk.Label(
    pred_box,
    text="Predicted value: ",
    font=("Times New Roman", 13, "bold"),
    bg=THEME["result_bg"],
    fg=THEME["result_fg"],
    justify="left"
)
pred_value_label.grid(row=0, column=0, sticky="w", padx=12, pady=12)


# ---------- Right panel: ANN figure ----------
right = tk.Frame(main, bg=THEME["right_bg"])
right.grid(row=0, column=1, sticky="nsew", padx=(15, 0))
right.grid_rowconfigure(1, weight=1)
right.grid_columnconfigure(0, weight=1)

figure_title = tk.Label(
    right,
    text="ANN Observed vs Predicted Figure (optional)",
    font=("Times New Roman", 18, "bold"),
    bg=THEME["right_bg"],
    fg=THEME["figure_title_fg"]
)
figure_title.grid(row=0, column=0, sticky="ew", pady=(0, 10))
figure_title.configure(anchor="center")

canvas = tk.Canvas(right, bg=THEME["canvas_bg"], highlightthickness=0)
canvas.grid(row=1, column=0, sticky="nsew")
scroll = ttk.Scrollbar(right, orient="vertical", command=canvas.yview)
scroll.grid(row=1, column=1, sticky="ns")
canvas.configure(yscrollcommand=scroll.set)

img_container = tk.Frame(canvas, bg=THEME["canvas_bg"])
canvas.create_window((-20, 0), window=img_container, anchor="nw")

def show_ann_figure():
    for w in img_container.winfo_children():
        w.destroy()

    if not os.path.exists(ANN_FIGURE_PATH):
        tk.Label(
            img_container,
            text=f"Missing optional file: {ANN_FIGURE_PATH}",
            fg=THEME["error_fg"],
            bg=THEME["canvas_bg"],
            font=("Times New Roman", 14)
        ).pack(pady=20)
        return

    img = Image.open(ANN_FIGURE_PATH)
    max_w = 720

    if img.width > max_w:
        ratio = max_w / img.width
        img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)

    photo = ImageTk.PhotoImage(img)
    lbl = tk.Label(img_container, image=photo, bg=THEME["canvas_bg"])
    lbl.image = photo
    lbl.pack(anchor="n")

show_ann_figure()

def _update_scrollregion(_):
    canvas.configure(scrollregion=canvas.bbox("all"))

img_container.bind("<Configure>", _update_scrollregion)

app.mainloop()
